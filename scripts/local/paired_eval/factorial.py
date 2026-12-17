"""P4 paired 2x2 analysis. Reuse the P2 request keys and question bootstrap."""

import json
from pathlib import Path

import pandas as pd

from compare import KEY, paired, read

TAGS = {"A": "ep4", "B": "p4b", "C": "p4c", "D": "g3"}
EDGES = ("BA", "CA", "DC", "DB", "DA")
BUDGETS = (4096, 8192, 16384)


def outcomes(frame, domain):
    # Budget cuts are retrospective. No truncated prefix is regraded.
    data = {domain: frame.score}
    if domain != "if":
        assert (
            frame.max_tokens.eq(16384).all()
            and frame.finish.isin(["stop", "length"]).all()
        )
        assert frame.tokens.between(1, 16384).all()
        correct = frame.finish.eq("stop") & frame.score.eq(1)
        for cap in BUDGETS:
            data[f"{domain}_{cap}"] = (correct & frame.tokens.le(cap)).astype(int)
        data[f"{domain}_late"] = data[f"{domain}_16384"] - data[f"{domain}_4096"]
        data[f"{domain}_length"] = frame.tokens
    return data


def contrast(base, treatment, length):
    result = paired(base, treatment)
    # paired() reports 100 times the mean difference. Length is in tokens.
    scale = 100 if length else 1
    return dict(
        delta=result["delta_pp"] / scale, ci95=[x / scale for x in result["ci95"]]
    )


def analyze():
    result = {}
    for domain in ("if", "math", "code"):
        frames = {cell: read(tag, domain) for cell, tag in TAGS.items()}
        for f in frames.values():
            pd.testing.assert_frame_equal(frames["A"][KEY], f[KEY])
        data = {cell: outcomes(f, domain) for cell, f in frames.items()}
        for metric in data["A"]:
            length = metric.endswith("_length")
            scores = {c: f.assign(score=data[c][metric]) for c, f in frames.items()}
            row = {"n": len(scores["A"]), "cells": {}, "comparisons": {}}
            for c, f in scores.items():
                row["cells"][c] = dict(
                    mean=f.score.mean() * (1 if length else 100),
                    total=int(f.score.sum()),
                )
            for hi, lo in EDGES:
                row["comparisons"][hi + "-" + lo] = contrast(
                    scores[lo], scores[hi], length
                )
            # Bootstrap the within-question interaction, preserving all four pairings.
            a, b, c, d = (scores[x] for x in "ABCD")
            row["comparisons"]["(D-C)-(B-A)"] = contrast(
                b.assign(score=b.score - a.score),
                d.assign(score=d.score - c.score),
                length,
            )
            result[metric] = row
    return result


def main():
    result = analyze()
    out = Path("logs/p4")
    out.mkdir(exist_ok=True, parents=True)
    (out / "factorial.json").write_text(json.dumps(result, indent=2) + "\n")
    for key, row in result.items():
        values = " ".join(f"{c}={v['mean']:.2f}" for c, v in row["cells"].items())
        print(f"{key:15} {values}")
        for label, comparison in row["comparisons"].items():
            low, high = comparison["ci95"]
            print(f"  {label} {comparison['delta']:+.2f} [{low:+.2f}, {high:+.2f}]")


if __name__ == "__main__":
    main()
