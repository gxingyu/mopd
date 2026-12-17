"""Aggregate only complete, paired runs. Percentages are on the 0–100 scale."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from prepare import OUT, SETS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paired_eval"))
from compare import paired  # noqa: E402

RUN = OUT / "stage1"
KEY = ["dataset", "idx", "rep"]
FIELDS = ["top_k", "top_p", "enable_thinking", "stop_token_ids"]


def read_rows(folder, n, k):
    records = {}
    for file in folder.glob("part0_*.jsonl"):
        with file.open() as f:
            for row in map(json.loads, f):
                key = tuple(row[c] for c in KEY)
                assert key not in records
                del row["completion"]
                records[key] = row
    with (folder / "scores.jsonl").open() as f:
        rows = list(map(json.loads, f))
    for row in rows:
        key = tuple(row[c] for c in KEY)
        original = records.pop(key)
        assert all(row[c] == v for c, v in original.items())
        assert row["score"] in (0, 1)
    assert not records and len(rows) == n * k
    frame = pd.DataFrame(rows).sort_values(KEY).reset_index(drop=True)
    assert frame.dataset.nunique() == 1
    assert frame.idx.tolist() == np.repeat(np.arange(n), k).tolist()
    assert frame.rep.tolist() == list(range(k)) * n
    return frame


def metrics(frame):
    g = frame.groupby(["dataset", "idx"]).score
    lengths = frame.tokens
    result = dict(
        questions=g.ngroups,
        responses=len(frame),
        correct=int(frame.score.sum()),
        score=100 * float(g.mean().mean()),
        any_correct=int(g.max().sum()),
        pass_rate=100 * float(g.max().mean()),
        mean_tokens=float(lengths.mean()),
        median_tokens=float(lengths.median()),
        p90_tokens=float(lengths.quantile(0.9)),
        p95_tokens=float(lengths.quantile(0.95)),
        over4096=int((lengths > 4096).sum()),
        over8192=int((lengths > 8192).sum()),
        truncated=int((frame.finish == "length").sum()),
        empty_think=int(frame.empty_think.sum()),
        think_tag=int(frame.think_tag.sum()),
    )
    if "status" in frame:
        result["statuses"] = frame.status.value_counts().to_dict()
    return result


def comparison(a, b):
    pd.testing.assert_frame_equal(a[FIELDS], b[FIELDS])
    return dict(student=metrics(a), teacher=metrics(b), paired=paired(a, b))


def if_average(frames):
    # Equal weights for the two benchmarks regardless of sample count.
    rng = np.random.default_rng(42)
    scores = np.zeros(2)
    bootstrap = np.zeros(20000)
    for a, b in frames:
        scores += 50 * np.array([a.score.mean(), b.score.mean()])
        diff = (b.score - a.score).to_numpy()
        bootstrap += 50 * rng.choice(diff, size=(20000, len(diff))).mean(axis=1)
    return dict(
        student=scores[0],
        teacher=scores[1],
        delta_pp=scores[1] - scores[0],
        ci95=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
    )


def durations(folder, cards):
    def number(card, field):
        return int((RUN / folder / f"{card}.{field}").read_text())

    seconds = {}
    for card in cards:
        assert number(card, "status") == 0
        seconds[card] = number(card, "end") - number(card, "start")
        assert seconds[card] > 0
    return dict(seconds=seconds, gpu_hours=sum(seconds.values()) / 3600)


def main():
    result = {
        "generate": durations("generate", range(8)),
        "probe": durations("probe", [3, 4, 7]),
    }
    by_domain = {"math": [], "code": [], "if": []}
    for source, (n, k) in SETS.items():
        domain, label = source.split("/")
        pair = [read_rows(RUN / role / source, n, k) for role in ("student", domain)]
        by_domain[domain].append(pair)
        result[label] = comparison(*pair)
    for domain, pairs in by_domain.items():
        merged = [
            pd.concat(items, ignore_index=True) for items in zip(*pairs, strict=True)
        ]
        if domain == "math":
            result["aime"] = comparison(*merged)
        else:
            # Pool lengths only. v5 is auxiliary, IF scores are benchmark-weighted.
            result[domain + "_lengths"] = {
                role: {
                    k: v
                    for k, v in metrics(frame).items()
                    if k
                    in (
                        "responses",
                        "mean_tokens",
                        "over4096",
                        "over8192",
                        "empty_think",
                        "think_tag",
                        "truncated",
                    )
                }
                for role, frame in zip(("student", "teacher"), merged, strict=True)
            }
    result["if_average"] = if_average(by_domain["if"])
    text = json.dumps(result, indent=2, allow_nan=False)
    (RUN / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
