"""Tests for sampled-token diagnostics, DP collection and candidate clipping."""

import json

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla
from verl.workers.actor.stale_metrics import append_step, drift_chunk, encode_domains, pack_epoch, reduce_drift


def config():
    return OmegaConf.create(dict(ppo_epochs=1, clip_ratio=0.2, clip_ratio_low=None, clip_ratio_high=0.28))


@pytest.mark.parametrize("k", [2, 16])
def test_vanilla_topk_clip_denominator_and_gradient(k):
    old = torch.full((1, 2, k), -6.0)
    new = old.clone()
    new[0, 0, : k // 2] += 0.5
    new[0, 1] += 0.5
    new.requires_grad_()
    loss, metrics = compute_policy_loss_vanilla(
        old, new, torch.ones_like(old), torch.tensor([[1, 0]]), config=config(), return_topk_clip_counts=True
    )
    assert metrics["actor/pg_clipfrac"] == 0.5
    assert metrics["_topk_clip_counts"].tolist() == [k // 2]
    assert loss.item() == pytest.approx(-k * 1.14)
    loss.backward()
    expected = torch.zeros_like(new)
    expected[0, 0, k // 2 :] = -1
    torch.testing.assert_close(new.grad, expected)


def chunk(ids, ratios, valid, clips, weights=None, active=None):
    mask = torch.tensor(valid)
    inputs = dict(
        old_log_probs=torch.full(mask.shape, -4.0),
        response_mask=mask,
        domain_id=torch.tensor(ids),
    )
    if weights is not None:
        inputs["domain_loss_weight"] = torch.tensor(weights)
    return drift_chunk(
        inputs, torch.tensor(ratios).log() - 4, mask if active is None else torch.tensor(active), torch.tensor(clips)
    )


def test_dp_pool_uneven_domains_and_padding(tmp_path):
    # Worker 0 sees one math token. Worker 1 sees three, and is the only IF worker.
    a = chunk([0], [[2.0, 99, 99]], [[1, 0, 0]], [2], [1.5])
    b = chunk([0], [[1.0, 1, 1]], [[1, 1, 1]], [0], [0.5])
    c = chunk([2], [[1.25, 0.7, 9]], [[1, 1, 1]], [1], active=[[1, 1, 0]])
    workers = [DataProto(meta_info={"metrics": {"_mt_opd_drift": [pack_epoch(chunks)]}}) for chunks in [[a], [b, c]]]
    pooled = DataProto.concat(workers).meta_info["metrics"]["_mt_opd_drift"]
    result = reduce_drift(pooled, ["math", "code", "if"], 2, config())
    p = "stale_diag/math/epoch_0/"
    assert result[p + "valid_tokens"] == 4
    assert result[p + "ppo_kl"] == pytest.approx(-np.log(2) / 4)
    assert result[p + "clipfrac"] == 0.25
    assert result[p + "ratio_p95"] == pytest.approx(1.85)
    assert result[p + "ratio_max"] == pytest.approx(2.0)
    assert result[p + "topk_clipfrac"] == 0.25
    assert result["stale_diag/math/domain_weight_mean"] == 1
    assert result["stale_diag/if/epoch_0/clipfrac"] == 0.5
    assert result["stale_diag/if/epoch_0/active_frac"] == pytest.approx(2 / 3)
    assert result["stale_diag/code/epoch_0/valid_tokens"] == 0
    assert "stale_diag/code/epoch_0/ppo_kl" not in result
    assert result["actor/pg_clipfrac"] == 3 / 12
    path = tmp_path / "run" / "metrics.jsonl"
    for step in (1, 2):
        append_step(path, step, {**result, "numpy": np.int64(step)})
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 2]
    assert rows[1]["data"]["numpy"] == 2


def test_empty_mask_and_unknown_domain():
    assert encode_domains(["if", "unknown", "math"], ["math", "if"]).tolist() == [1, -1, 0]
    with pytest.raises(ValueError, match="unique"):
        encode_domains(["if"], ["if", "if"])
    empty = chunk([-1], [[float("nan")]], [[0]], [0])
    result = reduce_drift([[pack_epoch([empty])]], ["math"], 16, config())
    assert result["actor/pg_clipfrac"] == 0
    assert result["stale_diag/_unrouted/epoch_0/valid_tokens"] == 0
    assert all(np.isfinite(list(result.values())))


def test_reject_candidate_scores_as_sampled_tokens():
    old = torch.zeros(1, 2, 16)
    with pytest.raises(ValueError, match="sampled-token"):
        drift_chunk({"old_log_probs": old}, old, torch.ones(1, 2), torch.zeros(1))
