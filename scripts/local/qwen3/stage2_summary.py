"""Recompute paired benchmark, behavior and token-weighted training statistics."""

import argparse
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from prepare import SETS, OUT, SOURCE
from summary import read_rows, FIELDS
from compare import KEY
from audit import audit, records, DOMAINS, BASE
from evals.verifier.score_functions.math.aime import score_aime_row

GROUPS = [f"r{r}" for r in (1, 2, 4, 8, 16, 32)]
TAGS = ["student", "teacher", *GROUPS]
EXTRA = ["r64", "r128", "r256"]
FIXED = ["r32", *EXTRA]
REFRESH = [tag + "_refresh" for tag in FIXED]


def path(tag, source):
    if tag in GROUPS or tag in EXTRA or tag in REFRESH:
        return BASE / tag / "evaluation" / "student" / source
    role = source.split("/")[0] if tag == "teacher" else tag
    return OUT / "stage1" / role / source


def read(tag, source):
    folder = path(tag, source)
    frame = read_rows(folder, *SETS[source])
    # Stage-one grade files omit the raw completion. Join it back only to
    # measure generated tags and the sensitivity of AIME extraction.
    raw = {}
    for file in folder.glob("part0_*.jsonl"):
        for row in records(file):
            raw[row["idx"], row["rep"]] = row["completion"]
    texts = [raw[i, j] for i, j in zip(frame.idx, frame.rep, strict=True)]
    frame["extra_end"] = ["</think>" in text for text in texts]
    frame["truncated"] = frame.finish == "length"
    if source.startswith("math/"):
        answers = pq.read_table(
            SOURCE / "eval" / (source + ".parquet"), columns=["answer"]
        )["answer"].to_pylist()
        frame["raw_score"] = [
            int(score_aime_row(dict(completion=text, answer=answers[i])))
            for i, text in zip(frame.idx, texts, strict=True)
        ]
    return frame


def behavior(frame):
    result = dict(
        n=len(frame),
        mean_tokens=float(frame.tokens.mean()),
        truncated=int(frame.truncated.sum()),
        extra_end=int(frame.extra_end.sum()),
        correct=int(frame.score.sum()),
    )
    if "status" in frame:
        misses = frame.status == "no_code"
        result.update(
            no_code=int(misses.sum()), both=int((misses & frame.truncated).sum())
        )
    if "raw_score" in frame:
        result.update(
            raw_correct=int(frame.raw_score.sum()),
            changed=int((frame.raw_score != frame.score).sum()),
        )
    return result


def bootstrap(arr, rng, repeats):
    # arr[question, model, statistic] keeps all repetitions of a question together.
    n = len(arr)
    values = arr.reshape(n, -1)
    out = np.empty((repeats, values.shape[1]))
    for start in range(0, repeats, 500):
        count = min(500, repeats - start)
        draws = rng.integers(n, size=(count, n))
        weights = np.zeros((count, n))
        np.add.at(weights, (np.arange(count)[:, None], draws), 1)
        out[start : start + count] = weights @ values / n
    return out.reshape(repeats, *arr.shape[1:])


def paired(frames, tags=TAGS, repeats=20000):
    rng = np.random.default_rng(42)
    scores = {}
    for source, (n, k) in SETS.items():
        per = []
        for tag in tags:
            f = frames[tag][source]
            pd.testing.assert_frame_equal(
                frames[tags[0]][source][KEY + FIELDS], f[KEY + FIELDS]
            )
            s = f.score.to_numpy().reshape(n, k)
            per.append(np.stack([s.mean(1), s.max(1)], axis=-1))
        arr = np.stack(per, axis=1) * 100
        stats = np.concatenate(
            [arr.mean(0, keepdims=True), bootstrap(arr, rng, repeats)]
        )
        label = source.split("/")[1]
        scores[label] = stats[:, :, 0]
        if k > 1:
            scores[label + "_pass"] = stats[:, :, 1]
    for suffix in ("", "_pass"):
        scores["aime" + suffix] = (
            scores["aime24" + suffix] + scores["aime25" + suffix]
        ) / 2
    scores["if"] = (scores["ifeval_aligned"] + scores["ifbench_test_aligned"]) / 2
    scores["macro"] = (scores["aime"] + scores["livecodebench_v6"] + scores["if"]) / 3
    result = {tag: {} for tag in tags}
    for metric, s in scores.items():
        for i, tag in enumerate(tags):
            diff = s[:, i] - s[:, tags.index("r1")]
            result[tag][metric] = dict(
                score=float(s[0, i]),
                vs_r1=float(diff[0]),
                vs_student=float(s[0, i] - s[0, tags.index("student")]),
                ci95=np.percentile(diff[1:], [2.5, 97.5]).tolist(),
            )
            if tag in REFRESH:
                fixed = tag.removesuffix("_refresh")
                change = s[:, i] - s[:, tags.index(fixed)]
                result[tag][metric].update(
                    vs_fixed=float(change[0]),
                    ci95_fixed=np.percentile(change[1:], [2.5, 97.5]).tolist(),
                )
            if "r32" in tags and tag in EXTRA:
                delta = s[:, i] - s[:, tags.index("r32")]
                result[tag][metric].update(
                    vs_r32=float(delta[0]),
                    ci95_r32=np.percentile(delta[1:], [2.5, 97.5]).tolist(),
                )
    return result


def training(tag):
    info = audit(tag)
    m = [row["data"] for row in records(BASE / tag / "metrics.jsonl")]
    info["by_epoch"] = {}
    for d in DOMAINS:
        stats = []
        for i in range(int(tag.removesuffix("_refresh")[1:])):
            p = f"stale_diag/{d}/epoch_{i}/"
            n = sum(row[p + "valid_tokens"] for row in m)
            assert n == info["tokens"][d] > 0
            stats.append(
                {
                    k: sum(
                        row[p + "valid_tokens"] * row[p + k]
                        for row in m
                        if row[p + "valid_tokens"]
                    )
                    / n
                    for k in ("ppo_kl", "clipfrac_2d", "actor_entropy")
                }
            )
        info["by_epoch"][d] = stats
    ev = BASE / tag / "evaluation"
    assert int((ev / "status").read_text()) == 0
    starts = list(ev.glob("*.start"))
    assert len(starts) == 4
    seconds = []
    for file in starts:
        assert int(file.with_suffix(".status").read_text()) == 0
        seconds.append(
            int(file.with_suffix(".end").read_text()) - int(file.read_text())
        )
    assert min(seconds) > 0
    info["eval_gpu_h"] = sum(seconds) / 3600
    info["timing"] = {
        key: sum(row["timing_s/" + key] for row in m)
        for key in ("gen", "reward", "update_actor", "step")
    }
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--refresh",
        action="store_true",
        help="Pair Refresh with each same-R fixed run.",
    )
    mode.add_argument(
        "--extended",
        action="store_true",
        help="Compare all nine runs, keeping the six-run report intact.",
    )
    args = parser.parse_args()
    groups = GROUPS + EXTRA if args.extended else GROUPS
    if args.refresh:
        groups = ["r1", *FIXED, *REFRESH]
        # Do not reopen or write any historical checkpoint for a paired re-analysis.
        previous = json.loads((BASE / "extended/summary.json").read_text())
        runs = {tag: previous["training"][tag] for tag in ["r1", *FIXED]}
        runs.update({tag: training(tag) for tag in REFRESH})
    else:
        runs = {tag: training(tag) for tag in groups}
    tags = ["student", "teacher", *groups]
    frames = {tag: {src: read(tag, src) for src in SETS} for tag in tags}
    metrics = paired(frames, tags)
    behaviors = {}
    for tag, sources in frames.items():
        b = {src: behavior(frame) for src, frame in sources.items()}
        for domain in DOMAINS:
            b[domain] = behavior(
                pd.concat(
                    [
                        frame
                        for src, frame in sources.items()
                        if src.startswith(domain + "/")
                    ]
                )
            )
        behaviors[tag] = b
        print(tag, metrics[tag]["macro"], flush=True)
    assert sum(row["updates"] for row in runs.values()) == 256 * len(groups)
    assert sum(row["rollouts"] for row in runs.values()) == (
        286 if args.refresh else 511 if args.extended else 504
    )
    assert sum(behaviors[tag][d]["n"] for tag in groups for d in DOMAINS) == 2689 * len(
        groups
    )
    output = dict(training=runs, scores=metrics, behavior=behaviors)
    dest = (BASE / "extended" if args.extended else BASE) / "summary.json"
    if args.refresh:
        dest = BASE / "refresh/summary.json"
        for tag in tags:
            if tag not in REFRESH:
                assert behaviors[tag] == previous["behavior"][tag]
                for key, vals in metrics[tag].items():
                    for stat, value in vals.items():
                        np.testing.assert_allclose(
                            value, previous["scores"][tag][key][stat], atol=1e-9, rtol=0
                        )
    dest.with_suffix(".tmp").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    main()
