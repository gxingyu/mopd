from pathlib import Path
import runpy
import pandas as pd
import pytest

from evals.verifier.score_functions.math.aime import score_aime_row

folder = Path(__file__).resolve().parents[2] / "scripts/local/paired_eval"
paired = runpy.run_path(str(folder / "compare.py"))["paired"]
final_answer = runpy.run_path(str(folder / "score.py"))["final_answer"]


def test_thinking_does_not_leak():
    assert not final_answer(r"<think>\boxed{23}")
    text = final_answer(r"<think>\boxed{3}</think>\boxed{7} or \boxed{42} (step 17)")
    assert score_aime_row(dict(completion=text, answer="42"))
    assert final_answer("  no reasoning  ") == "no reasoning"


def test_bootstrap_unit_and_pairing():
    a = pd.DataFrame(
        dict(
            dataset=["aime24"] * 4,
            idx=[0, 0, 1, 1],
            rep=[0, 1, 0, 1],
            sample_id=["a", "a", "b", "b"],
            prompt_hash=["x", "x", "y", "y"],
            seed=[1, 2, 3, 4],
            temperature=0.6,
            max_tokens=100,
            score=[0, 0, 1, 0],
        )
    )
    b = a.copy()
    b["score"] = [1, 1, 0, 0]
    r = paired(a, b)
    assert r["questions"] == 2 and r["wins"] == r["losses"] == 1
    assert r["delta_pp"] == 25 and r["ci95"] == [-50, 100]
    b.loc[0, "seed"] = 42
    with pytest.raises(AssertionError):
        paired(a, b)


def test_budget_cuts(monkeypatch):
    monkeypatch.syspath_prepend(str(folder))
    outcomes = runpy.run_path(str(folder / "factorial.py"))["outcomes"]
    df = pd.DataFrame(
        dict(
            max_tokens=16384,
            tokens=[4096, 4097, 8192, 8193, 16384, 90],
            score=[1, 1, 1, 1, 1, 0],
            finish=["stop"] * 4 + ["length", "stop"],
        )
    )
    result = outcomes(df, "code")
    assert [result[f"code_{cap}"].sum() for cap in [4096, 8192, 16384]] == [1, 3, 4]
    assert result["code_late"].sum() == 3
    assert result["code"].sum() == 5
    assert result["code_length"].tolist() == df.tokens.tolist()
