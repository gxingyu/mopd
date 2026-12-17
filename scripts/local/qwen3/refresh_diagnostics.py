"""Pool refresh diagnostics by valid token count, keeping both epoch and global time."""

import sys

import numpy as np
import pandas as pd

from audit import BASE, DOMAINS, records
from verl.workers.actor.sampled_refresh import FIELDS

OUT = BASE / "refresh"
GROUPS = (32, 64, 128, 256)
METRICS = ["ppo_kl", "clipfrac_2d", "actor_entropy", *FIELDS]


def rows_for(tag):
    r = int(tag.split("_")[0][1:])
    for batch, record in enumerate(records(BASE / tag / "metrics.jsonl"), 1):
        assert record["step"] == batch
        m = record["data"]
        for e in range(r):
            for d in DOMAINS:
                key = f"stale_diag/{d}/epoch_{e}/"
                n = m[key + "valid_tokens"]
                if n:
                    yield dict(
                        R=r,
                        batch=batch,
                        update=(batch - 1) * r + e + 1,
                        epoch=e + 1,
                        domain=d,
                        tokens=n,
                        **{k: m[key + k] for k in METRICS},
                    )


def pool(rows, keys):
    full = pd.concat([rows, rows.assign(domain="all")], ignore_index=True)
    full[METRICS] = full[METRICS].mul(full.tokens, axis=0)
    grouped = full.groupby([*keys, "domain"])[["tokens", *METRICS]].sum()
    grouped[METRICS] = grouped[METRICS].div(grouped.tokens, axis=0)
    assert np.isfinite(grouped.values).all()
    np.testing.assert_allclose(
        grouped.ppo_kl, grouped.signed_change, atol=2e-6, rtol=2e-6
    )
    np.testing.assert_allclose(
        grouped.flip, grouped.pos_to_neg + grouped.neg_to_pos, atol=1e-7
    )
    np.testing.assert_allclose(grouped.refresh_clip, grouped.clipfrac_2d, atol=1e-7)
    assert (grouped.gradient_flip <= grouped.flip + 1e-9).all()
    grouped["weighted_flip"] = grouped.abs_fixed_flipped / grouped.abs_fixed.replace(
        0, np.nan
    )
    return grouped.reset_index()


def main():
    tags = sys.argv[1:] or [f"r{r}_refresh" for r in GROUPS]
    rows = pd.DataFrame(row for tag in tags for row in rows_for(tag))
    avg = pool(rows, ["R", "epoch"])
    end = avg[avg.R == avg.epoch]
    print(
        end[
            [
                "R",
                "domain",
                "ppo_kl",
                "abs_change",
                "flip",
                "weighted_flip",
                "gradient_flip",
                "gradient_on",
                "gradient_off",
                "clipfrac_2d",
                "actor_entropy",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
    if len(sys.argv) == 1:
        assert len(rows.drop_duplicates(["R", "update"])) == 1024 and len(
            avg
        ) == 4 * sum(GROUPS)
        avg.to_csv(OUT / "by_round.csv", index=False)
        pool(rows, ["R", "batch", "update", "epoch"]).to_csv(
            OUT / "updates.csv", index=False
        )


if __name__ == "__main__":
    main()
