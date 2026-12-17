"""Cross-prompt state retrieval and matched same-action direction controls."""

import argparse
from collections import defaultdict
import json
import time

import numpy as np
import pandas as pd
from safetensors import safe_open
import torch
import torch.nn.functional as F

from state_data import BASE, DOM, model_path, records

SIZES = (16, 32, 64, 128)


def load(role, x):
    data = torch.load(BASE / "hidden" / role / f"{x['idx']}.pt", weights_only=True)
    assert data["sha256"] == x["sha256"] and data["h"].shape[0] == len(
        x["response_ids"]
    )
    return data


def head(role):
    path = model_path(role)
    name = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]["lm_head.weight"]
    return safe_open(path / name, framework="pt").get_tensor("lm_head.weight").cuda()


def positions(n):
    return np.linspace(0, n - 1, min(n, 8), dtype=int)


def metadata(x, adv, fmt):
    y = x["response_ids"]
    ids = x["prompt_ids"] + y
    off = len(x["prompt_ids"])
    n = len(y)
    j = np.arange(n)
    pre = np.asarray(ids[off - 1 : -1])
    seen = set()
    repeated = []
    suffix = []
    for i in range(off, off + n):
        block = tuple(ids[i - 8 : i])
        repeated.append(block in seen)
        seen.add(block)
        suffix.append(hash(tuple(ids[i - 4 : i])))
    flags = np.stack([j < 4, fmt[pre], fmt[y], j >= n - 2, repeated], axis=1)
    return pd.DataFrame(
        dict(
            idx=x["idx"],
            pos=j,
            length=n,
            action=y,
            prev=pre,
            suffix=suffix,
            segment=4 * j // n,
            boundary=flags[:, 0],
            prev_format=flags[:, 1],
            action_format=flags[:, 2],
            end=flags[:, 3],
            repeat=flags[:, 4],
            clean=~flags.any(1),
            adv=adv,
            uniform=np.isin(j, positions(n)),
        )
    )


def sample_queries(meta, threshold, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _, g in meta.groupby("idx"):
        for sign in (-1, 1):
            candidates = g.index[(g.adv * sign) > threshold]
            if len(candidates):
                n = min(len(candidates), 16)
                q = g.loc[rng.choice(candidates, n, replace=False)].copy()
                q["weight"] = len(candidates) / n
                out.append(q)
    if not out:
        return meta.iloc[:0].assign(weight=0)
    return pd.concat(out)


def matrix(q, b):
    return F.normalize(q.cuda().float(), dim=1) @ F.normalize(b.cuda().float(), dim=1).T


def best(sim, indices):
    if not len(indices):
        return np.full(len(sim), np.nan), np.full(len(sim), -1)
    vals, idx = sim.index_select(1, torch.as_tensor(indices, device=sim.device)).max(
        dim=1
    )
    return vals.cpu().numpy(), indices[idx.cpu().numpy()]


def append_nn(rows, query, bank, sim, indices, method, size):
    val, nn = best(sim, indices)
    frame = query.copy()
    frame["cos"] = val
    frame["method"] = method
    frame["size"] = size
    frame["candidates"] = len(indices)
    for k in ["idx", "pos", "clean", "action", "adv"]:
        frame["b_" + k] = bank[k].to_numpy()[nn] if len(indices) else np.nan
    rows.append(frame)


def action_gap(h_t, h_s, z_t, z_s, wt, ws, ii, aa):
    # At each candidate prefix evaluate exactly the held-out query action.
    t = (h_t[ii].float() * wt[aa].float()).sum(-1) - z_t[ii]
    s = (h_s[ii].float() * ws[aa].float()).sum(-1) - z_s[ii]
    return (t - s).cpu().numpy()


def matched(q, b, sim, rng, params, size, clean):
    groups = defaultdict(list)
    prev, seg, b_idx, b_pos, b_act = (
        b[k].to_numpy() for k in ["prev", "segment", "idx", "pos", "action"]
    )
    for i in np.flatnonzero(
        (b.idx.to_numpy() < size) & (b.clean.to_numpy() if clean else True)
    ):
        groups[(prev[i], seg[i])].append(i)
    suffix = b.suffix.to_numpy()
    paired = []
    picks = []
    for j, x in enumerate(q.itertuples()):
        if clean and not x.clean:
            continue
        pool = np.array(groups[(x.prev, x.segment)], dtype=int)
        if clean:
            pool = pool[suffix[pool] != x.suffix]
        if len(pool) < 2:
            continue
        scores = sim[j, torch.as_tensor(pool, device=sim.device)].cpu().numpy()
        k = scores.argmax()
        control = rng.choice(
            np.delete(np.arange(len(pool)), k), min(len(pool) - 1, 16), replace=False
        )
        take = np.r_[k, control]
        picks.extend([(a, x.action) for a in pool[take]])
        paired.append(
            dict(
                idx=x.idx,
                pos=x.pos,
                action=x.action,
                adv=x.adv,
                weight=x.weight,
                filtered=clean,
                size=size,
                n=len(pool),
                cos=scores[k],
                random_cos=scores[control].mean(),
                b_idx=b_idx[pool[k]],
                b_pos=b_pos[pool[k]],
                same=b_act[pool[k]] == x.action,
                m=len(take),
            )
        )
    if not paired:
        return pd.DataFrame()
    ii, aa = torch.tensor(picks, device=sim.device).T
    gaps = np.concatenate(
        [
            action_gap(*params, i, a)
            for i, a in zip(ii.split(2048), aa.split(2048), strict=True)
        ]
    )
    offset = 0
    for row in paired:
        part = gaps[offset : offset + row["m"]]
        offset += len(part)
        agree = part * row["adv"] > 0
        row.update(
            nn_gap=part[0],
            hit=float(agree[0]),
            control=agree[1:].mean(),
            zeros=(part == 0).sum(),
            strong=float(abs(part[0]) > 0.8),
            control_strong=(abs(part[1:]) > 0.8).mean(),
        )
    return pd.DataFrame(paired)


def cross(domain, xs, query, qt, qs, out):
    # Same encoder on both sides of each row. Only the eight evenly spaced states per reply.
    for role, h in [(domain, qt), ("student", qs)]:
        for target in DOM:
            pieces = []
            labels = []
            for x in xs[:128]:
                if x["domain"] == target:
                    part = load(role, x)["h"]
                    pieces.append(part[positions(len(part))])
                    labels.extend([x["idx"]] * len(pieces[-1]))
            sim = matrix(h, torch.cat(pieces))
            for size in SIZES:
                inds = np.flatnonzero(np.array(labels) < size)
                v, _ = best(sim, inds)
                out.append(
                    query[["idx", "pos"]].assign(
                        domain=domain, encoder=role, target=target, size=size, cos=v
                    )
                )


def run(domain, xs, fmt):
    rng = np.random.default_rng(42)
    samples = []
    groups = [[], []]
    for x in xs:
        if x["domain"] != domain:
            continue
        t, s = load(domain, x), load("student", x)
        adv = (t["lp"] - s["lp"]).numpy()
        meta = metadata(x, adv, fmt)
        groups[int(x["idx"] >= 128)].append((meta, t["h"], s["h"], t["z"], s["z"]))
        samples.append(
            dict(
                domain=domain,
                idx=x["idx"],
                length=len(meta),
                stop=x["finish"] == "stop",
                high=sum(abs(adv) > 0.8),
                pos=sum(adv > 0.8),
                neg=sum(adv < -0.8),
            )
        )

    def concat(items):
        parts = list(zip(*items))
        return (
            pd.concat(parts[0], ignore_index=True),
            *(torch.cat(p) for p in parts[1:]),
        )

    b, bt, bs, tz, sz = concat(groups[0])
    p, pt, ps, _, _ = concat(groups[1])
    del groups
    print(domain, len(b), len(p), time.time())
    out = BASE / domain
    out.mkdir(exist_ok=True)
    pd.DataFrame(samples).to_csv(out / "counts.csv", index=False)
    u = p[p.uniform].copy()
    u["weight"] = 1
    cr = []
    cross(domain, xs, u, pt[u.index.to_numpy()], ps[u.index.to_numpy()], cr)
    pd.concat(cr).to_csv(out / "cross.csv", index=False)
    rows = []
    pairs = []
    bc = b.idx.to_numpy()
    bclean = b.clean.to_numpy()
    params = (bt.cuda(), bs.cuda(), tz.cuda(), sz.cuda(), head(domain), head("student"))
    check = np.arange(0, len(b), max(1, len(b) // 512))
    gap = action_gap(*params, check, b.action.to_numpy()[check])
    err = abs(gap - b.adv.to_numpy()[check]).max()
    print("same action score error", err)
    assert err < 0.001
    for label, th in [
        ("uniform", None),
        ("high", 0.8),
        ("tail", np.quantile(abs(p.adv), 0.95)),
    ]:
        q = u if th is None else sample_queries(p, th, 42)
        print(label, th, len(q))
        if q.empty:
            continue
        sim = matrix(pt[q.index.to_numpy()], bt)
        for size in SIZES:
            inside = bc < size
            if label == "uniform":
                append_nn(
                    rows,
                    q,
                    b,
                    sim,
                    np.flatnonzero(inside & b.uniform.to_numpy()),
                    "eight",
                    size,
                )
            append_nn(rows, q, b, sim, np.flatnonzero(inside), label, size)
            if label != "uniform":
                bhigh = np.abs(b.adv.to_numpy()) > (
                    0.8 if label == "high" else np.quantile(abs(b.adv), 0.95)
                )
                inds = np.flatnonzero(inside & bhigh)
                append_nn(rows, q, b, sim, inds, label + "_only", size)
                append_nn(
                    rows,
                    q,
                    b,
                    sim,
                    rng.choice(np.flatnonzero(inside), len(inds), replace=False),
                    label + "_equal",
                    size,
                )
            if label == "high":
                for clean in [False, True]:
                    pairs.append(matched(q, b, sim, rng, params, size, clean))
                idx = np.flatnonzero(inside & bclean)
                cleanq = np.flatnonzero(q.clean.to_numpy())
                sub = sim[cleanq][:, idx]
                sub.masked_fill_(
                    torch.tensor(q.suffix.to_numpy()[cleanq], device="cuda")[:, None]
                    == torch.tensor(b.suffix.to_numpy()[idx], device="cuda")[None, :],
                    -2,
                )
                val, ii = best(sub, np.arange(len(idx)))
                rows.append(
                    q.iloc[cleanq].assign(
                        cos=np.where(val < 0, np.nan, val),
                        method="filtered",
                        size=size,
                        candidates=len(idx),
                    )
                )
                if size == 16:
                    for ix in np.unique(bc[inside]):
                        append_nn(
                            rows,
                            q,
                            b,
                            sim,
                            np.flatnonzero(inside & (bc != ix)),
                            f"drop{ix}",
                            size,
                        )
        if label == "high":
            # Per-trajectory maxima allow random libraries without rerunning model inference.
            vals = torch.stack(
                [
                    sim[:, a:z].amax(1)
                    for a, z in zip(
                        np.r_[0, np.flatnonzero(np.diff(bc)) + 1],
                        np.r_[np.flatnonzero(np.diff(bc)) + 1, len(bc)],
                        strict=True,
                    )
                ],
                1,
            )
            np.savez(
                out / "per_item.npz",
                scores=vals.cpu().numpy(),
                idx=q.idx.to_numpy(),
                weight=q.weight.to_numpy(),
                bank=np.unique(bc),
            )
        del sim
    pd.concat(rows).assign(domain=domain).to_csv(out / "neighbors.csv", index=False)
    pd.concat(pairs).assign(domain=domain).to_csv(out / "matched.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    print(BASE, {k: str(model_path(k)) for k in (*DOM, "student")})
    if not a.dry_run:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path("student"))
        fmt = np.array(
            [not any(c.isalnum() for c in tokenizer.decode([i])) for i in range(151936)]
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        xs = records()
        for domain in DOM:
            run(domain, xs, fmt)
