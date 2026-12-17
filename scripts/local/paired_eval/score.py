"""Score a complete generation, matching each sample to its source row."""

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from langdetect import DetectorFactory

from evals.verifier.score_functions.instruction_following.ifeval import score_ifeval
from evals.verifier.score_functions.math.aime import score_aime_row

DATA = Path("datasets/Open-MOPD-Data/eval")


def final_answer(text):
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return "" if "<think>" in text else text.strip()


def load(out, part, datasets):
    rows = {}
    for path in out.glob(f"part{part}_*.jsonl"):
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                key = r["dataset"], r["idx"], r["rep"]
                assert key not in rows, key
                rows[key] = r
    for source, n, repeats in datasets:
        data = pq.ParquetFile(DATA / (source + ".parquet"))
        assert data.metadata.num_rows == n
        i = 0
        for batch in data.iter_batches(batch_size=4):
            for entry in batch.to_pylist():
                candidates = []
                for j in range(repeats):
                    r = rows.pop((entry["dataset"], i, j))
                    assert r["sample_id"] == str(entry["sample_id"])
                    r["completion"] = final_answer(r["completion"])
                    candidates.append(r)
                yield entry, candidates
                i += 1
    assert not rows


def write(out, name, rows):
    path = out / f"{name}.jsonl"
    with path.with_suffix(".tmp").open("w") as f:
        for row in rows:
            row.pop("completion")
            f.write(json.dumps(row) + "\n")
    path.with_suffix(".tmp").replace(path)


def score_if(out):
    random.seed(42)
    np.random.seed(42)
    DetectorFactory.seed = 42
    df, rows = [], []
    for entry, (row,) in load(out, 0, [("if/ifeval_aligned", 541, 1)]):
        meta = json.loads(entry["metadata"])
        assert meta["prompt"] == entry["prompt"][-1]["content"]
        df.append(
            dict(
                prompt=meta["prompt"],
                metadata=entry["metadata"],
                completion=row["completion"],
            )
        )
        rows.append(row)
    df = pd.DataFrame(df)
    assert df["prompt"].is_unique
    result = score_ifeval(df, out)
    for row, score in zip(rows, result.pop("per_row_strict"), strict=True):
        row["score"] = int(score)
    print(out, result)
    (out / "if.json").write_text(json.dumps(result, indent=2))
    write(out, "if_scores", rows)


def score_long(out, root, code_repeats=1):
    from sandbox import score_code

    math = []
    datasets = [
        ("math/aime24", 30, 8),
        ("math/aime25", 30, 8),
        ("code/livecodebench_v5", 167, code_repeats),
        ("code/livecodebench_v6", 175, code_repeats),
    ]

    def codes():
        for entry, rows in load(out, 1, datasets):
            if entry["dataset"].startswith("aime"):
                for row in rows:
                    row["score"] = int(
                        score_aime_row(
                            dict(completion=row["completion"], answer=entry["answer"])
                        )
                    )
                    math.append(row)
            else:
                for row in rows:
                    yield json.loads(entry["metadata"]), row

    code = score_code(codes(), root)
    assert len(math) == 480 and len(code) == 342 * code_repeats
    write(out, "math_scores", math)
    write(out, "code_scores", code)


if __name__ == "__main__":
    for tag in sys.argv[2:]:
        out = Path("logs/p2") / tag
        if sys.argv[1] == "if":
            score_if(out)
        else:
            score_long(out, sys.argv[1])
