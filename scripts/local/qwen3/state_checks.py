"""Consistency checks and common-support sensitivity for frozen state probes."""

import json
import numpy as np
import pandas as pd
import torch

from state_data import BASE, DOM, records
from state_summary import read, direction, metrics


def main():
    xs = records()
    nn = read("neighbors")
    pairs = read("matched")
    stats = read("counts")
    cross = read("cross")
    for x in xs:
        i = x["idx"]
        f = BASE / "hidden"
        s, t = [
            torch.load(f / k / f"{i}.pt", weights_only=True)
            for k in ["student", x["domain"]]
        ]
        a = (t["lp"] - s["lp"]).numpy()
        assert len(a) == len(x["response_ids"]) and np.isfinite(a).all()
        assert int((np.abs(a) > 0.8).sum()) == int(
            stats.loc[stats.idx == i, "high"].iloc[0]
        )
        if not i:
            print("trajectory hashes validated, unpadded responses", len(xs))
    for d in DOM:
        z = np.load(BASE / d / "per_item.npz")
        for n in [16, 32, 64, 128]:
            v = z["scores"][:, z["bank"] < n].max(1)
            y = nn[(nn.domain == d) & (nn["size"] == n) & (nn.method == "high")]
            assert np.allclose(y.cos, v, atol=1e-6)
            u = nn[(nn.domain == d) & (nn["size"] == n) & (nn.method == "eight")]
            x = cross[(cross.encoder == d) & (cross.target == d) & (cross["size"] == n)]
            assert np.allclose(u.cos, x.cos, atol=1e-6)
    assert (pairs.b_idx < pairs["size"]).all() and (
        pairs.cos + 1e-6 >= pairs.random_cos
    ).all()
    assert ((pairs.adv * pairs.nn_gap > 0) == pairs.hit).all()
    for x in pairs.itertuples():
        q, b = xs[x.idx], xs[x.b_idx]
        assert (
            q["domain"] == b["domain"] == x.domain
            and q["response_ids"][x.pos] == x.action
        )
        qy, by = q["response_ids"], b["response_ids"]
        a = q["prompt_ids"] + qy[: x.pos]
        c = b["prompt_ids"] + by[: x.b_pos]
        assert a[-1] == c[-1] and 4 * x.pos // len(qy) == 4 * x.b_pos // len(by)
        if x.filtered:
            assert a[-4:] != c[-4:]
    common = pairs[pairs.filtered].copy()
    common = common[common.groupby(["idx", "pos"])["size"].transform("size") == 4]
    rows = []
    for (d, n), g in common.groupby(["domain", "size"]):
        vals, _ = direction(g)
        rows.append(dict(domain=d, size=n, **vals))
    frame = pd.DataFrame(rows)
    frame.to_csv(BASE / "common.csv", index=False)
    print("common", frame.groupby("size")[["nn", "control", "delta"]].mean())
    for n in (16, 128):
        u = nn[(nn["size"] == n) & (nn.method == "uniform")]
        z = u[u.cos >= 0.95]
        print(
            n,
            "uniform >=.95",
            len(z),
            "boundary",
            sum(z.pos == 0),
            "end",
            sum(z.pos == z.length - 1),
            "repeat",
            sum(z.repeat),
        )
        print("eligible", len(nn[(nn["size"] == n) & (nn.method == "filtered")]))
        g = pairs[pairs.filtered & (pairs["size"] == n)]
        print(
            "token weighted difference", np.average(g.hit - g.control, weights=g.weight)
        )
        print(
            "fraction of matches with absolute gap < 1e-3",
            np.mean(abs(g.nn_gap) < 0.001),
        )
    print(
        "high, weighted by prompt",
        metrics(nn.loc[(nn["size"] == 16) & (nn.method == "high")]),
    )
    h = {}
    for stage in ["generate", "encode", "retrieve"]:
        times = []
        for p in BASE.glob(stage + "*.log"):
            lines = p.read_text().splitlines()
            times.append(int(lines[-1]) - int(lines[0]))
        assert len(times) == (1 if stage == "retrieve" else 8)
        h[stage] = dict(seconds=times, gpu_hours=sum(times) / 3600)
    print(h)
    (BASE / "time.json").write_text(json.dumps(h, indent=2))
    print("verified", len(pairs), "matches")


if __name__ == "__main__":
    main()
