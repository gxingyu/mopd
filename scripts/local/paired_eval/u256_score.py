"""Grade U256 once and summarize lengths, empty thinking and question-level pass rates."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from p5_features import REPS, SIZES, segments
from score import score_if, score_long


def summarize(out):
    raw = {}
    for path in sorted(out.glob("part*_*.jsonl")):
        with path.open() as f:
            for row in map(json.loads, f):
                key = row["dataset"], row["idx"], row["rep"]
                assert key not in raw and row["max_tokens"] == 16384
                thought, _, unclosed, missing = segments(row["completion"])
                raw[key] = (
                    row["tokens"],
                    not thought.strip() and not unclosed and not missing,
                )
    summary = {}
    for domain, repeats in REPS.items():
        groups = defaultdict(list)
        lengths, empty = [], []
        with (out / f"{domain}_scores.jsonl").open() as f:
            for row in map(json.loads, f):
                key = row["dataset"], row["idx"], row["rep"]
                tokens, blank = raw.pop(key)
                assert row["score"] in (0, 1) and row["tokens"] == tokens
                lengths.append(tokens)
                empty.append(blank)
                groups[key[:2]].append(row["score"])
        assert len(groups) == sum(SIZES[domain].values()) and all(
            len(g) == repeats for g in groups.values()
        )
        metric = "strict" if domain == "if" else f"mean@{repeats}"
        results = dict(
            responses=len(lengths),
            avg_tokens=mean(lengths),
            empty_think_rate=mean(empty),
        )
        results[metric] = mean(mean(g) for g in groups.values())
        if repeats > 1:
            results[f"pass@{repeats}"] = mean(any(g) for g in groups.values())
        summary[domain] = results
    assert not raw
    summary["macro"] = mean(
        [summary["code"]["mean@4"], summary["math"]["mean@8"], summary["if"]["strict"]]
    )
    # eval.sh launches one worker per GPU. Each writes one Math/Code shard.
    gpu_count = len(list(out.glob("part1_*.jsonl")))
    assert gpu_count > 0
    elapsed = int((out / "end").read_text()) - int((out / "start").read_text())
    summary["eval_gpu_h"] = elapsed * gpu_count / 3600
    return summary


if __name__ == "__main__":
    tag, jail = sys.argv[1:]
    out = Path("logs/p2") / tag
    score_if(out)
    score_long(out, jail, code_repeats=4)
    results = summarize(out)
    (out / "summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results))
