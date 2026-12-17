"""U256 evaluation reuses the same generated responses for all metrics."""

import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("gpu_count", [4, 8])
def test_summary(tmp_path, monkeypatch, gpu_count):
    monkeypatch.syspath_prepend(str(Path("scripts/local/paired_eval").resolve()))
    from u256_score import REPS, SIZES, summarize

    (tmp_path / "start").write_text("100")
    (tmp_path / "end").write_text("1000")
    with (tmp_path / "part1_0.jsonl").open("w") as raw:
        for domain, sources in SIZES.items():
            with (tmp_path / f"{domain}_scores.jsonl").open("w") as scores:
                for name, size in sources.items():
                    for i in range(size):
                        for rep in range(REPS[domain]):
                            row = dict(dataset=name, idx=i, rep=rep, tokens=rep + 1)
                            text = [
                                "<think>  </think>",
                                "<think>",
                                "x",
                                "<think>a</think>",
                            ][rep % 4]
                            print(
                                json.dumps(
                                    dict(**row, completion=text, max_tokens=16384)
                                ),
                                file=raw,
                            )
                            print(
                                json.dumps(dict(**row, score=int(rep == 0))),
                                file=scores,
                            )
    shard = tmp_path / "part1_0.jsonl"
    rows = shard.read_text().splitlines(keepends=True)
    for rank in range(gpu_count):
        (tmp_path / f"part1_{rank}.jsonl").write_text("".join(rows[rank::gpu_count]))
    results = summarize(tmp_path)
    assert (
        results["math"]["pass@8"]
        == results["code"]["pass@4"]
        == results["if"]["strict"]
        == 1
    )
    assert results["code"]["mean@4"] == 0.25
    assert results["math"]["mean@8"] == 0.125
    assert results["code"]["empty_think_rate"] == 0.25
    assert results["math"]["avg_tokens"] == 4.5
    assert results["eval_gpu_h"] == gpu_count / 4
