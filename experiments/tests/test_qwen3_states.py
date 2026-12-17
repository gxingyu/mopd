"""Small CPU checks for the frozen trajectory analysis."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/local/qwen3"))
from state_data import shingles
from state_encode import score
from state_neighbors import best, metadata, positions, sample_queries, action_gap
from state_summary import direction, metrics


def test_state_before_action():
    class Echo:
        def model(self, input_ids, use_cache):
            return SimpleNamespace(
                last_hidden_state=torch.nn.functional.one_hot(input_ids, 6).float()
            )

    row = dict(prompt_ids=[0, 1], response_ids=[2, 3, 4], sha256="test")
    model = Echo()
    head = torch.arange(36).reshape(6, 6).float() / 10
    actual = score(model, head, row, device="cpu")
    assert actual["h"].argmax(1).tolist() == [1, 2, 3]
    expected = head.T.log_softmax(1)[[1, 2, 3], [2, 3, 4]]
    torch.testing.assert_close(actual["lp"], expected)
    head2 = head.flip(0)
    other = score(model, head2, row, device="cpu")
    delta = action_gap(
        actual["h"], other["h"], actual["z"], other["z"], head, head2, [0, 2], [4, 3]
    )
    ref = (head.T.log_softmax(1) - head2.T.log_softmax(1))[[1, 3], [4, 3]]
    np.testing.assert_allclose(delta, ref.numpy(), atol=1e-6)


def test_indices_and_no_candidates():
    assert positions(3).tolist() == [0, 1, 2]
    assert len(set(positions(8192))) == 8
    v, ii = best(torch.tensor([[0.8, 0.7, 0.6], [0.1, 0.9, 0.5]]), np.array([1, 2]))
    assert ii.tolist() == [1, 1]
    v, ii = best(torch.ones(2, 3), np.array([], dtype=int))
    assert np.isnan(v).all() and (ii == -1).all()
    assert shingles("ABC   12") == shingles("abc12")


def test_stratification_and_weighting():
    x = dict(idx=3, prompt_ids=list(range(12)), response_ids=[2, 3] * 32)
    m = metadata(
        x, np.r_[[0.8, -0.8], np.ones(40), -np.ones(22)], np.zeros(20, dtype=bool)
    )
    assert m.prev[0] == 11 and m.prev[1] == 2 and m.repeat.iloc[-1]
    q = sample_queries(m, 0.8, 42)
    assert len(q) == 32 and q.weight.sum() == 62 and q.pos.min() >= 2
    assert sample_queries(m, 2, 42).empty
    g = pd.DataFrame(dict(idx=[1, 1, 2], weight=[2.0, 1.0, 1.0], cos=[1.0, 1.0, 0.0]))
    assert metrics(g)["mean"] == pytest.approx(0.5)
    assert metrics(g)["weighted"] == pytest.approx(0.75)


def test_sign_and_prompt_cluster():
    g = pd.DataFrame(
        dict(
            idx=[1, 1, 1, 2],
            adv=[1, 1, -1, -1],
            weight=1.0,
            hit=[1, 1, 0, 0],
            control=0.0,
            cos=0.9,
            random_cos=0.6,
            same=False,
            strong=True,
            control_strong=True,
            zeros=0,
        )
    )
    stats, boot = direction(g)
    assert stats["delta"] == 0.5 and np.all(boot == 0.5)
