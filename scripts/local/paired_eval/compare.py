"""Question-paired, release-stratified bootstrap for two checkpoint evaluations."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path("logs/p2")
KEY = [
    "dataset",
    "idx",
    "rep",
    "sample_id",
    "prompt_hash",
    "seed",
    "temperature",
    "max_tokens",
]
SIZES = dict(
    ifeval=541, aime24=240, aime25=240, livecodebench_v5=167, livecodebench_v6=175
)


def summarize(df):
    return dict(
        n=len(df),
        correct=int(df.score.sum()),
        accuracy=100 * df.score.mean(),
        truncated=int((df.finish == "length").sum()),
        no_think_end=int(df.think_tokens.isna().sum()),
        median_closed_think=float(df.think_tokens.median())
        if df.think_tokens.notna().any()
        else None,
        median_tokens=float(df.tokens.median()),
    )


def paired(a, b):
    pd.testing.assert_frame_equal(a[KEY], b[KEY])
    diff = (b.score - a.score).groupby([a.dataset, a.idx]).mean()
    rng = np.random.default_rng(42)
    boot = np.zeros(20000)
    for _, block in diff.groupby(level=0):
        boot += rng.choice(block.to_numpy(), size=(len(boot), len(block))).sum(axis=1)
    wins = int((diff > 0).sum())
    losses = int((diff < 0).sum())
    result = dict(
        questions=len(diff),
        wins=wins,
        losses=losses,
        delta_pp=100 * diff.mean(),
        ci95=np.percentile(boot * 100 / len(diff), [2.5, 97.5]).tolist(),
    )
    if len(a) == len(diff):
        result["mcnemar_p"] = (
            binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
        )
    return result


def read(tag, domain):
    df = (
        pd.read_json(
            ROOT / tag / f"{domain}_scores.jsonl", lines=True, dtype={"sample_id": str}
        )
        .sort_values(KEY)
        .reset_index(drop=True)
    )
    expected = {
        k: v
        for k, v in SIZES.items()
        if k.startswith(
            {"if": "ifeval", "math": "aime", "code": "livecodebench"}[domain]
        )
    }
    assert df.dataset.value_counts().to_dict() == expected
    assert (
        not df.duplicated(["dataset", "idx", "rep"]).any()
        and df.score.isin([0, 1]).all()
    )
    return df


def compare(t1, t2, domains):
    result = {}
    for domain in domains:
        a, b = read(t1, domain), read(t2, domain)
        for name in [domain] + (sorted(a.dataset.unique()) if domain != "if" else []):
            x, y = [z if name == domain else z[z.dataset == name] for z in (a, b)]
            r = {t1: summarize(x), t2: summarize(y), **paired(x, y)}
            result[name] = r
            print(
                f"{name:18} {r[t1]['accuracy']:6.2f} {r[t2]['accuracy']:6.2f} {r['delta_pp']:+6.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]  +{r['wins']} -{r['losses']}"
            )
    return result


if __name__ == "__main__":
    a, b = sys.argv[1:3]
    domains = sys.argv[3:] or ["if", "math", "code"]
    result = compare(a, b, domains)
    if len(domains) == 3:
        (ROOT / f"{b}_vs_{a}.json").write_text(json.dumps(result, indent=2) + "\n")
