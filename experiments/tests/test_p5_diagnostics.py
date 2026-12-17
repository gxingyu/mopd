"""Synthetic checks for reconstructing cap hits without seeing individual replies."""

import runpy
from pathlib import Path


import numpy as np
import pytest


FOLDER = Path(__file__).resolve().parents[2] / "scripts/local/paired_eval"
hits_module = runpy.run_path(str(FOLDER / "p5_hits.py"))
DOMAINS = hits_module["DOMAINS"]
infer = hits_module["infer"]
possible_chunks = hits_module["possible_chunks"]


def simulated(rng, lengths, domains=None):
    prompts = rng.integers(128, 900, 16)
    if domains is None:
        domains = rng.choice(3, size=16, p=[0.25, 0.25, 0.5])
    # Match the trainer's integer mask reductions and FP32 division.
    work = (prompts + lengths) * (24576 + prompts + lengths)
    m = {
        "prompt_length/mean": prompts.mean(),
        "prompt_length/min": prompts.min(),
        "prompt_length/max": prompts.max(),
        "global_seqlen/max": int(work.reshape(4, 4).sum(axis=1).max()),
        "response_length/mean": lengths.mean(),
        "response_length/min": lengths.min(),
        "response_length/clip_ratio": (lengths == 4096).mean(),
    }
    truth = []
    for i, d in enumerate(DOMAINS):
        m[f"stale_diag/{d}/epoch_0/valid_tokens"] = int(lengths[domains == i].sum())
        truth.append(int(((domains == i) & (lengths == 4096)).sum()))
    chunks = []
    total = 0
    for i in range(0, 4096, 1024):
        n = int((lengths - i).clip(0, 1024).sum())
        chunks.append(n)
        if n:
            hits = int(rng.binomial(n * 16, 0.93))
            total += hits
            m[f"val-topk/overlap_ratio_chunk_{i}_{i + 1024}"] = float(
                np.float32(hits / (n * 16))
            )
    m["val-topk/overlap_ratio"] = float(np.float32(total / (lengths.sum() * 16)))
    return m, domains.tolist(), prompts.tolist(), tuple(chunks), tuple(truth)


def test_prebalance_distinguishes_domains():
    # Both (3,2,2) and (3,3,1) satisfy the three totals. The largest
    # contiguous shard has two cap-length code samples and one math hit.
    rng = np.random.default_rng(42)
    domains = np.array([2, 0, 0, 2, 2, 2, 2, 1, 2, 2, 2, 1, 1, 0, 1, 2])
    lengths = np.array(
        [
            27,
            4096,
            4096,
            120,
            300,
            400,
            436,
            631,
            4096,
            1126,
            2340,
            4096,
            4096,
            4096,
            4096,
            2408,
        ]
    )
    m, labels, prompts, chunks, truth = simulated(rng, lengths, domains)
    assert chunks in possible_chunks(m, 7)
    assert truth == (3, 3, 1)
    assert infer(m, labels, prompts) == ([truth], "prebalance_max")


@pytest.mark.parametrize("length", [1, 1024, 2048, 3072, 4095, 4096])
def test_uniform_and_boundary_lengths(length):
    m, domains, prompts, chunks, truth = simulated(
        np.random.default_rng(56), np.full(16, length)
    )
    assert chunks in possible_chunks(m, sum(truth))
    assert infer(m, domains, prompts)[0] == [truth]


@pytest.fixture()
def analysis(monkeypatch):
    monkeypatch.syspath_prepend(str(FOLDER))
    import p5_features
    import p5_compare

    return p5_features, p5_compare


def test_segments_truncation_and_distinct_answer(analysis):
    f, _ = analysis
    assert f.segments("<think>unfinished") == ("unfinished", "", True, False)
    assert f.segments("<think>work</think>answer") == ("work", "answer", False, False)
    assert f.segments("answer") == ("", "answer", False, True)
    assert f.answer_value(r"<think>\boxed{5}") is None
    assert f.answer_value(r"<think>\boxed{5}</think>\boxed{007}") == 7
    assert [f.bucket("stop", n) for n in (4096, 4097, 8192, 8193, 16384)] == [
        "short",
        "medium",
        "medium",
        "long",
        "long",
    ]
    assert f.bucket("length", 16384) == "cap"


def test_repeat_rules(analysis):
    f, _ = analysis
    spaced = f.repeated("", list(range(12)) * 16)
    assert spaced["repeat"] and not spaced["dense"] and spaced["gram_count"] == 16
    assert f.repeated("", [1] * 700)["dense"]
    assert f.repeated(("a" * 60 + "\n") * 5, range(1024))["repeat"]
    assert not f.repeated("hello\n" * 100, range(1024))["repeat"]


def test_questions_keep_replicates_together(analysis):
    import pandas as pd

    _, a = analysis
    df = pd.DataFrame(
        dict(
            dataset=["test"] * 8,
            idx=[0] * 4 + [1] * 4,
            sample_id=["A"] * 4 + ["B"] * 4,
            tokens=[1, 3, 1, 3, 8, 8, 8, 8],
            score=[1, 0, 1, 0, 0, 0, 0, 0],
            truncated=False,
            long_stop=False,
            long_win=False,
            short_win=False,
            repeat=False,
            dense=False,
            empty_think=False,
            unclosed=False,
            no_code=False,
            no_code_stop=False,
        )
    )
    q = a.per_question(df, "code")
    assert q["mean"].mean() == 0.25 and q.passed.mean() == 0.5
    assert q.gap.mean() == 0.25 and q.length_sd.mean() == 0.5
    w = a.resamples(np.array(["a", "b", "b"]), draws=100)
    assert (w[:, 0] == 1).all() and (w[:, 1:].sum(axis=1) == 2).all()
    assert set(w[:, 1]) == {0, 1, 2}


def test_decomposition_and_symptom_priority(analysis):
    import pandas as pd

    _, a = analysis
    normal = dict(dense=False, truncated=False, status="-2", tokens=9000)
    assert [
        a.failure_kind(normal | edits)
        for edits in (
            dict(tokens=4096),
            dict(truncated=True, status="no_code"),
            dict(dense=True, truncated=True),
            dict(status="no_code", tokens=300),
            {},
        )
    ] == [1, 2, 3, 4, 5]
    data = {
        e: pd.DataFrame(
            dict(
                bucket=a.BUCKETS + ["short" if e == 4 else "long"],
                score=[1, 0, 0, 0, 1],
            )
        )
        for e in a.DEPTHS
    }
    out = (
        a.decomposition(a.buckets(data))
        .groupby(["depth", "base"])
        .sum(numeric_only=True)
    )
    assert np.allclose(out.total, 0)
    assert out.loc[(8, 4), "mix"] < 0 and out.loc[(8, 4), "rate"] > 0


def test_empty_think_is_distinct_from_missing_and_unclosed(analysis):
    from types import SimpleNamespace

    f, _ = analysis
    char_tok = SimpleNamespace(
        encode=lambda text, **kw: SimpleNamespace(ids=list(map(ord, text)))
    )

    def extract(text):
        return f.features(
            dict(think_tokens=None, tokens=len(text), finish="stop"),
            text,
            char_tok,
            "code",
        )

    assert extract("<think>\n</think>code")["empty_think"]
    assert not extract("<think>\n")["empty_think"]
    assert not extract("no tags")["empty_think"]
    assert not extract("<think>work</think>code")["empty_think"]


def test_math_excludes_missing_answers_from_distinct_count(analysis):
    import pandas as pd

    _, a = analysis
    df = pd.DataFrame(
        dict(
            dataset="aime",
            idx=[0] * 8 + [1] * 8,
            sample_id=["x"] * 8 + ["y"] * 8,
            tokens=200,
            score=0,
            truncated=False,
            long_stop=False,
            long_win=False,
            short_win=False,
            repeat=False,
            dense=False,
            empty_think=False,
            unclosed=False,
            final_int=[7, 7, 3, 1000] + [None] * 12,
        )
    )
    q = a.per_question(df, "math")
    assert q.distinct.tolist() == [3, 0]
    assert q.distinct_in_range.tolist() == [2, 0]
    assert q.same_pairs.tolist() == [2, 0] and q.valid_pairs.tolist() == [12, 0]
