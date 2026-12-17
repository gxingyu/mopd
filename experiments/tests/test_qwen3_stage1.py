"""Protocol tests for the local Qwen3 cross-scale evaluation."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.fixture
def stage(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts/local/qwen3").resolve()))
    import generate
    import grade
    import prepare
    import summary

    return generate, grade, prepare, summary


def test_non_thinking_clean(stage, monkeypatch):
    _, _, prep, _ = stage
    monkeypatch.setitem(prep.SYSTEM, "math", hashlib.sha256(b"known").hexdigest())
    system = dict(role="system", content="known")
    user = dict(role="user", content="  keep this\n")
    assert prep.clean([system, user], "math") == [user]
    for bad in [
        [user],
        [dict(system, content="other"), user],
        [system, dict(user, content="/no_think")],
    ]:
        with pytest.raises(ValueError):
            prep.clean(bad, "math")


@pytest.mark.parametrize(
    "source,k,temperature",
    [
        ("math/aime24", 8, 0.7),
        ("code/livecodebench_v6", 4, 0.7),
        ("if/ifeval_aligned", 1, 0),
    ],
)
def test_partition_and_generation_contract(
    stage, tmp_path, monkeypatch, source, k, temperature
):
    gen, grade, prep, _ = stage

    class Tokenizer:
        def apply_chat_template(self, prompt, **kw):
            assert kw == dict(
                tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            return prompt[-1]["content"] + prep.PREFIX

    monkeypatch.setattr(gen, "CLEAN", tmp_path)
    monkeypatch.setitem(prep.SETS, source, (2, k))
    path = tmp_path / "eval" / (source + ".parquet")
    path.parent.mkdir(parents=True)
    data = [
        dict(
            prompt=[dict(role="user", content=str(i))], dataset=source, sample_id=str(i)
        )
        for i in range(2)
    ]
    pq.write_table(pa.Table.from_pylist(data), path)
    rows = [
        info for r in range(3) for _, _, info in gen.samples(source, Tokenizer(), r, 3)
    ]
    rows.sort(key=lambda row: (row["idx"], row["rep"]))
    assert rows == [info for _, _, info in gen.samples(source, Tokenizer(), 0, 1)]
    assert len(rows) == 2 * k
    for row in rows:
        assert row["temperature"] == temperature and row["stop_token_ids"] == [
            151645,
            151643,
        ]
        row.update(tokens=1, finish="stop", last_token=151645)
    monkeypatch.setattr(
        grade,
        "load",
        lambda *_: ((d, rows[i * k : (i + 1) * k]) for i, d in enumerate(data)),
    )
    monkeypatch.setattr(grade, "clean", lambda p, d: p)
    assert len(list(grade.verified_rows(tmp_path, source, Tokenizer()))) == 2 * k
    rows[0]["seed"] = -1
    with pytest.raises(AssertionError):
        list(grade.verified_rows(tmp_path, source, Tokenizer()))


def test_metrics(stage, tmp_path):
    _, _, _, report = stage
    rows = [
        dict(
            dataset="d",
            idx=i // 2,
            rep=i % 2,
            tokens=n,
            empty_think=False,
            think_tag=False,
            finish="length" if n == 16384 else "stop",
        )
        for i, n in enumerate([4096, 4097, 8192, 16384])
    ]
    raw = tmp_path / "part0_0.jsonl"
    raw.write_text("".join(json.dumps(dict(r, completion="x")) + "\n" for r in rows))
    (tmp_path / "scores.jsonl").write_text(
        "".join(
            json.dumps(dict(r, score=int(i == 0))) + "\n" for i, r in enumerate(rows)
        )
    )
    stats = report.metrics(report.read_rows(tmp_path, 2, 2))
    assert stats["score"] == 25 and stats["pass_rate"] == 50
    assert stats["over4096"] == 3 and stats["over8192"] == stats["truncated"] == 1
    raw.write_text(raw.read_text() * 2)
    with pytest.raises(AssertionError):
        report.read_rows(tmp_path, 2, 2)
    a = pd.DataFrame({"score": [0, 0]})
    b = pd.DataFrame({"score": [1, 1]})
    c = pd.DataFrame({"score": [0]})
    avg = report.if_average([(a, b), (c, c)])
    assert avg["delta_pp"] == 50 and avg["ci95"] == [50, 50]
