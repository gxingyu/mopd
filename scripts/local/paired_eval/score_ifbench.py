"""Grade the original IFBench_test prompts and pair the seven U256 runs."""

import hashlib
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
from langdetect import DetectorFactory

from compare import paired
from score import load, write
from evals.verifier.score_functions.instruction_following.ifbench import score_ifbench

ROOT = Path("logs/u256/ifbench")
SOURCE = "if/ifbench_test_aligned"
TAGS = ["u256mixsft", "u256r1", "u256r2", "u256r4", "u256r8", "u256r16", "u256r32"]


def score_run(out):
    random.seed(42)
    np.random.seed(42)
    DetectorFactory.seed = 42
    prompts, rows = [], []
    for entry, (row,) in load(out, 0, [(SOURCE, 300, 1)]):
        meta = json.loads(entry["metadata"])
        assert entry["dataset"] == "ifbench_test"
        assert meta["prompt"] == entry["prompt"][-1]["content"]
        assert row["max_tokens"] == 16384 and row["temperature"] == 1.0
        seed = hashlib.sha256(f"42:{SOURCE}:{row['idx']}:0".encode()).hexdigest()
        assert row["seed"] == int(seed[:8], 16) % 2147483647
        prompts.append(
            dict(prompt=meta["prompt"], metadata=meta, completion=row["completion"])
        )
        rows.append(row)
    df = pd.DataFrame(prompts)
    assert df.prompt.is_unique
    result = score_ifbench(df, out)
    assert result["scored_rows"] == 300
    for row, score in zip(rows, result.pop("per_row_strict"), strict=True):
        row["score"] = int(score)
    assert sum(x["score"] for x in rows) == result["correct"]
    write(out, "ifbench_scores", rows)
    scores = pd.DataFrame(rows)
    seconds = int((out / "end").read_text()) - int((out / "start").read_text())
    result.update(
        avg_tokens=float(scores.tokens.mean()),
        truncated=int((scores.finish == "length").sum()),
        eval_gpu_h=seconds / 3600,
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return scores, result


def main():
    frames, results = {}, {}
    for tag in TAGS:
        out = ROOT / tag
        assert int((out / "status").read_text()) == 0
        frames[tag], results[tag] = score_run(out)
        print(tag, results[tag], flush=True)
    for tag in TAGS:
        for ref in TAGS[:2]:
            if tag != ref:
                results[tag]["vs_" + ref] = paired(frames[ref], frames[tag])
    (ROOT / "paired.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
