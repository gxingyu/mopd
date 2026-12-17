"""Paired sensitivity, examples and actual teacher disagreement at common states."""

import numpy as np
import pandas as pd
import torch
from state_data import records, DOM, BASE, model_path
from state_summary import read, direction


def conflicts(xs):
    rows = []
    for x in xs[:128]:

        def logp(role):
            z = torch.load(BASE / "hidden" / role / f"{x['idx']}.pt", weights_only=True)
            assert z["sha256"] == x["sha256"]
            return z["lp"].numpy()

        s = logp("student")
        a = {k: logp(k) - s for k in DOM}
        v = a[x["domain"]]
        keep = abs(v) > 0.8
        for k in DOM:
            out = (a[k] * v < 0) & keep
            rows.append(
                dict(
                    domain=x["domain"],
                    idx=x["idx"],
                    other=k,
                    n=sum(keep),
                    opposite=sum(out),
                    strong=sum(out & (abs(a[k]) > 0.8)),
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(BASE / "conflicts.csv", index=False)
    for n in (16, 128):
        g = frame[frame.idx < n].copy()
        g["rate"] = g.strong / g.n
        print(n, g.pivot_table(index="domain", columns="other", values="rate"))


def examples(xs, g):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path("student"))

    def prefix(i, j):
        return tok.decode(xs[i]["response_ids"][max(0, j - 18) : j])

    out = []
    for (d, hit), sub in g.groupby(["domain", "hit"]):
        r = sub.loc[sub.cos.idxmax()]
        out.append(
            dict(
                domain=d,
                agree=bool(hit),
                q=int(r.idx),
                b=int(r.b_idx),
                q_pos=int(r.pos),
                b_pos=int(r.b_pos),
                cosine=r.cos,
                query=prefix(r.idx, r.pos),
                bank=prefix(r.b_idx, r.b_pos),
                action=tok.decode([r.action]),
                q_gap=r.adv,
                b_gap=r.nn_gap,
            )
        )
    pd.DataFrame(out).to_json(
        BASE / "examples.json", orient="records", force_ascii=False, indent=2
    )


def sensitivity(p):
    common = p[p.groupby(["idx", "pos"])["size"].transform("size") == 4]
    rows = []
    draws = []
    for label, data in [("common", common), ("all", p)]:
        for n, g in data.groupby("size"):
            deltas = []
            token = []
            for j, d in enumerate(DOM):
                sub = g[g.domain == d]
                _, rep = direction(sub, 42 + j)
                assert len(rep) == 20000
                deltas.append(rep)
                token.append(np.average(sub.hit - sub.control, weights=sub.weight))
            vals = np.mean(deltas, 0)
            point = np.mean(
                [
                    direction(g[g.domain == d], 42 + j)[0]["delta"]
                    for j, d in enumerate(DOM)
                ]
            )
            lo, hi = np.quantile(vals, [0.025, 0.975])
            rows.append(
                dict(
                    scope=label,
                    size=n,
                    n=len(g),
                    delta=point,
                    low=lo,
                    high=hi,
                    token_macro=np.mean(token),
                    token_pooled=np.average(g.hit - g.control, weights=g.weight),
                )
            )
            if label == "common":
                draws.append(vals)
    print(
        "paired 128 - 16, common probes",
        np.quantile(draws[-1] - draws[0], [0.025, 0.975]),
    )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(BASE / "sensitivity.csv", index=False)


if __name__ == "__main__":
    xs = records()
    pairs = read("matched")
    clean = pairs[pairs.filtered]
    sensitivity(clean)
    examples(xs, clean[clean["size"] == 16])
    conflicts(xs)
