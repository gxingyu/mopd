"""Score a completed role offline, matching each reply to the untouched source row."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

from langdetect import DetectorFactory
import numpy as np
import pandas as pd

from prepare import OUT, ROLES, SETS, STOPS, clean, model_path, render
from evals.verifier.score_functions.instruction_following.ifbench import score_ifbench
from evals.verifier.score_functions.instruction_following.ifeval import score_ifeval
from evals.verifier.score_functions.math.aime import score_aime_row

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paired_eval"))
from score import load, write  # noqa: E402

RUN = OUT / "stage1"


def verified_rows(out, source, tok):
    domain = source.split("/")[0]
    params = (0.0, 1.0, -1) if domain == "if" else (0.7, 0.8, 20)
    for i, (entry, rows) in enumerate(load(out, 0, [(source, *SETS[source])])):
        text = render(tok, clean(entry["prompt"], domain))
        digest = hashlib.sha256(text.encode()).hexdigest()
        for j, row in enumerate(rows):
            key = hashlib.sha256(f"42:{source}:{i}:{j}".encode()).hexdigest()
            assert (
                row["prompt_hash"] == digest
                and row["seed"] == int(key[:8], 16) % 2147483647
            )
            assert (row["temperature"], row["top_p"], row["top_k"]) == params
            assert row["enable_thinking"] is False and row["stop_token_ids"] == STOPS
            assert 0 < row["tokens"] <= row["max_tokens"] == 16384
            assert (row["finish"] == "stop" and row["last_token"] in STOPS) or (
                row["finish"] == "length" and row["tokens"] == 16384
            )
            yield entry, row


def grade_if(out, source, pairs):
    random.seed(42)
    np.random.seed(42)
    DetectorFactory.seed = 42
    data, rows = [], []
    for entry, row in pairs:
        meta = json.loads(entry["metadata"])
        assert meta["prompt"] == entry["prompt"][-1]["content"]
        data.append(
            dict(prompt=meta["prompt"], metadata=meta, completion=row["completion"])
        )
        rows.append(row)
    frame = pd.DataFrame(data)
    assert frame.prompt.is_unique
    judge = score_ifbench if "ifbench" in source else score_ifeval
    result = judge(frame, out)
    for row, verdict in zip(rows, result.pop("per_row_strict"), strict=True):
        row["score"] = int(verdict)
    assert sum(r["score"] for r in rows) == result["correct"]
    (out / "judge.json").write_text(json.dumps(result, indent=2) + "\n")
    return rows


def grade(role, tok, *, run=RUN):
    for source, (n, reps) in SETS.items():
        domain = source.split("/")[0]
        if role not in ("student", domain):
            continue
        out = run / role / source
        if (out / "scores.jsonl").exists():
            raise FileExistsError(out)
        pairs = verified_rows(out, source, tok)
        if domain == "code":
            from sandbox import score_code

            jail = (run / "jail.path").read_text().strip()
            rows = score_code(
                ((json.loads(entry["metadata"]), row) for entry, row in pairs), jail
            )
        elif domain == "math":
            rows = []
            for entry, row in pairs:
                row["score"] = int(
                    score_aime_row(
                        dict(completion=row["completion"], answer=entry["answer"])
                    )
                )
                rows.append(row)
        else:
            rows = grade_if(out, source, pairs)
        assert len(rows) == n * reps and all(row["score"] in (0, 1) for row in rows)
        write(out, "scores", rows)
        print(role, source, sum(r["score"] for r in rows), len(rows), flush=True)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    args = parser.parse_args()
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    grade(args.role, AutoTokenizer.from_pretrained(model_path("student")))
