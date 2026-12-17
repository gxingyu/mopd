"""Grade the four fresh Code replicates with the same isolated judge as P2."""

import hashlib
import json
from pathlib import Path
import sys

from sandbox import score_code
from score import load, write

SOURCES = [("code/livecodebench_v5", 167, 4), ("code/livecodebench_v6", 175, 4)]


def candidates(out, reference):
    with (reference / "code_scores.jsonl").open() as fp:
        original = {(r["dataset"], r["idx"]): r for r in map(json.loads, fp)}
    assert len(original) == 342
    for entry, rows in load(out, 0, SOURCES):
        meta = json.loads(entry["metadata"])
        old = original.pop((entry["dataset"], rows[0]["idx"]))
        assert len({old["seed"], *(r["seed"] for r in rows)}) == 5
        for row in rows:
            for key in (
                "sample_id",
                "idx",
                "dataset",
                "prompt_hash",
                "temperature",
                "max_tokens",
            ):
                assert row[key] == old[key]
            identity = f"42:code/{row['dataset']}:{row['idx']}:{row['rep'] + 1}"
            assert (
                row["seed"]
                == int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16)
                % 2147483647
            )
            yield meta, row
    assert not original


def main():
    tag, jail = sys.argv[1:]
    out = Path("logs/p5/u384/code4") / tag
    assert all(int((out / f"rank{r}.status").read_text()) == 0 for r in range(4))
    assert not (out / "code_scores.jsonl").exists()
    records = score_code(candidates(out, Path("logs/p2") / tag), jail)
    assert len(records) == 342 * 4
    print(tag, len(records), sum(r["score"] for r in records))
    write(out, "code_scores", records)


if __name__ == "__main__":
    main()
