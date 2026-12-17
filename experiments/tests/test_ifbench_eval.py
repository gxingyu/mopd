import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from evals.verifier.score_functions.instruction_following import common


def test_packaged_ifbench_registry(monkeypatch, tmp_path):
    # IFBench 0.2 exposes the registry through evaluation_lib, not a root module.
    registry = SimpleNamespace(INSTRUCTION_DICT={})

    def judge(inp, responses):
        ok = responses[inp.prompt] == "expected"
        return SimpleNamespace(follow_all_instructions=ok, follow_instruction_list=[ok])

    lib = SimpleNamespace(
        instructions_registry=registry,
        InputExample=SimpleNamespace,
        test_instruction_following_strict=judge,
        test_instruction_following_loose=judge,
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(common, "repo_path", lambda _: tmp_path)
    monkeypatch.setitem(sys.modules, "evaluation_lib", lib)
    monkeypatch.setitem(sys.modules, "instructions_registry", None)
    df = pd.DataFrame(
        [
            dict(prompt="a", completion="<think>text</think>expected"),
            dict(prompt="b", completion="wrong"),
        ]
    )
    result = common.score_ifeval_like(df, ifbench=True, details_dir=None)
    assert result["per_row_strict"] == [1.0, 0.0]


def test_ifbench_pairing_and_final_answer(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("scripts/local/paired_eval").resolve()))
    import score_ifbench as scoring
    import score
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.setattr(score, "DATA", tmp_path)
    source = tmp_path / (scoring.SOURCE + ".parquet")
    source.parent.mkdir()
    rows, jobs = [], []
    for i in range(300):
        text = f"  raw {i} "
        rows.append(
            dict(
                dataset="ifbench_test",
                sample_id=str(i),
                prompt=[{"content": text}],
                metadata=json.dumps(dict(prompt=text)),
            )
        )
        digest = hashlib.sha256(
            f"42:if/ifbench_test_aligned:{i}:0".encode()
        ).hexdigest()
        jobs.append(
            dict(
                dataset="ifbench_test",
                sample_id=str(i),
                idx=i,
                rep=0,
                seed=int(digest[:8], 16) % 2147483647,
                max_tokens=16384,
                temperature=1.0,
                tokens=12,
                finish="stop",
                completion=f"<think>hidden</think>final {i}",
            )
        )
    pq.write_table(pa.Table.from_pylist(rows), source)
    raw = tmp_path / "part0_0.jsonl"
    raw.write_text("".join(json.dumps(x) + "\n" for x in reversed(jobs)))
    (tmp_path / "start").write_text("10")
    (tmp_path / "end").write_text("910")

    def judge(df, out):
        assert df.prompt.tolist() == [f"  raw {i} " for i in range(300)]
        assert df.completion.tolist() == [f"final {i}" for i in range(300)]
        return dict(scored_rows=300, correct=150, per_row_strict=[0, 1] * 150)

    monkeypatch.setattr(scoring, "score_ifbench", judge)
    frame, summary = scoring.score_run(tmp_path)
    assert summary["eval_gpu_h"] == 0.25
    assert frame.score.sum() == 150
    jobs[0]["seed"] = -1
    raw.write_text("".join(json.dumps(x) + "\n" for x in jobs))
    with pytest.raises(AssertionError):
        scoring.score_run(tmp_path)
