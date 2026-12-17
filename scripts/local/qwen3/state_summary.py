"""Aggregate retrieval by prompt. Bootstrap entire held-out prompts within domains."""

import numpy as np
import pandas as pd

from state_data import BASE, DOM


def read(name):
    return pd.concat(
        [pd.read_csv(BASE / d / f"{name}.csv", low_memory=False) for d in DOM],
        ignore_index=True,
    )


def metrics(g):
    g = g.dropna(subset=["cos"])
    if not len(g):
        return {}
    w = g.weight.to_numpy()
    qw = w / g.groupby("idx").weight.transform("sum").to_numpy()
    qw = qw / qw.sum()
    v = g.cos.to_numpy()
    order = v.argsort()
    return dict(
        items=g.idx.nunique(),
        n=len(g),
        mean=v @ qw,
        median=v[order[np.searchsorted(qw[order].cumsum(), 0.5)]],
        c90=(v >= 0.90) @ qw,
        c95=(v >= 0.95) @ qw,
        c99=(v >= 0.99) @ qw,
        weighted=np.average(v, weights=w),
        weighted95=np.average(v >= 0.95, weights=w),
    )


def summarize(g, keys):
    return pd.DataFrame(
        [
            {**dict(zip(keys, k, strict=True)), **metrics(sub)}
            for k, sub in g.groupby(keys)
        ]
    )


def direction(g, seed=42):
    # Within question, estimate each sign separately by inverse inclusion probability.
    rng = np.random.default_rng(seed)
    blocks = []
    for sign in [-1, 1]:
        sub = g[g.adv * sign > 0]
        tmp = (
            sub[
                [
                    "hit",
                    "control",
                    "cos",
                    "random_cos",
                    "same",
                    "strong",
                    "control_strong",
                ]
            ]
            .multiply(sub.weight, axis=0)
            .assign(w=sub.weight)
            .groupby(sub.idx)
            .sum()
        )
        vals = tmp.div(tmp.w, axis=0).drop(columns="w")
        blocks.append(vals.reindex(np.sort(g.idx.unique())).to_numpy())
    arr = np.stack(blocks)
    means = pd.DataFrame(np.stack([pd.DataFrame(part).mean() for part in arr])).mean(
        skipna=False
    )
    signs = np.sum(np.isfinite(arr[:, :, 0]), axis=1)
    counts = rng.multinomial(
        len(g.idx.unique()), np.full(g.idx.nunique(), 1 / g.idx.nunique()), 20000
    )
    diff = arr[:, :, 0] - arr[:, :, 1]
    denom = counts @ np.isfinite(diff).T
    res = counts @ np.nan_to_num(diff).T
    ok = denom.min(1) > 0
    both = (res[ok] / denom[ok]).mean(1)
    lower, upper = np.quantile(both, [0.025, 0.975]) if len(both) else [np.nan, np.nan]
    stats = dict(
        n=len(g),
        questions=g.idx.nunique(),
        negative=signs[0],
        positive=signs[1],
        nn=means[0],
        control=means[1],
        delta=means[0] - means[1],
        low=lower,
        high=upper,
        nn_cos=means[2],
        ctrl_cos=means[3],
        same=means[4],
        strong=means[5],
        ctrl_strong=means[6],
        zeros=g.zeros.sum(),
        boot=len(both),
        negative_delta=pd.Series(diff[0]).mean(),
        positive_delta=pd.Series(diff[1]).mean(),
    )
    return stats, both


def run():
    counts = read("counts")
    assert len(counts) == 320 and counts.idx.nunique() == 320
    counts["role"] = np.select(
        [counts.idx < 16, counts.idx < 128], ["first", "more"], default="probe"
    )
    print(counts.groupby(["domain", "role"])[["length", "high", "pos", "neg"]].sum())
    print("no strong", counts.loc[counts.high == 0, ["domain", "idx", "length"]])
    nn = read("neighbors")
    cross = read("cross").assign(weight=1)
    assert (nn.idx >= 128).all() and (nn.b_idx.dropna() < 128).all()
    coverage = summarize(nn, ["method", "size", "domain"])
    coverage.to_csv(BASE / "coverage.csv", index=False)
    table = summarize(cross, ["encoder", "domain", "target", "size"])
    table.to_csv(BASE / "matrix.csv", index=False)
    pairs = read("matched")
    stats = []
    for (size, filtered), sub in pairs.groupby(["size", "filtered"]):
        entries = []
        reps = []
        for j, d in enumerate(DOM):
            # Reset seed by domain for independent, paired prompt resampling.
            a, rep = direction(sub[sub.domain == d], 42 + j)
            entries.append(a)
            reps.append(rep)
            stats.append(dict(size=size, filtered=filtered, domain=d, **a))
        m = pd.DataFrame(entries).mean(skipna=False).to_dict()
        for k in ("n", "questions", "positive", "negative", "zeros"):
            m[k] = sum(x[k] for x in entries)
        n = min(map(len, reps))
        m["boot"] = n
        if n:
            m["low"], m["high"] = np.quantile(
                np.mean([x[:n] for x in reps], 0), [0.025, 0.975]
            )
        else:
            m["low"] = m["high"] = np.nan
        stats.append(dict(size=size, filtered=filtered, domain="macro", **m))
    direction_table = pd.DataFrame(stats)
    direction_table.to_csv(BASE / "direction.csv", index=False)
    print(direction_table.to_string(index=False))
    print(
        coverage[coverage.method.isin(["high", "eight", "filtered"])].to_string(
            index=False
        )
    )
    # Draw random subsets of the same 128-item pool, preserving the observed domain quotas.
    rng = np.random.default_rng(42)
    draws = []
    for d in DOM:
        t = np.load(BASE / d / "per_item.npz")
        w = pd.DataFrame(dict(idx=t["idx"], w=t["weight"]))
        weights = w.w / w.groupby("idx").w.transform("sum")
        weights = weights.to_numpy() / weights.sum()
        for size in [16, 32, 64, 128]:
            n = sum(t["bank"] < size)
            values = []
            for _ in range(500):
                v = t["scores"][:, rng.choice(len(t["bank"]), n, replace=False)].max(1)
                values.append([weights @ v, weights @ (v >= 0.95)])
            draws.append(
                dict(
                    domain=d,
                    size=size,
                    **dict(
                        zip(
                            ["p05", "c05", "p50", "c50", "p95", "c95"],
                            np.quantile(values, [0.05, 0.5, 0.95], axis=0).flatten(),
                            strict=True,
                        )
                    ),
                )
            )
    pd.DataFrame(draws).to_csv(BASE / "subsets.csv", index=False)


if __name__ == "__main__":
    run()
