"""Sampled token routing and token-weighted diagnostics."""

import pytest
import torch
from omegaconf import OmegaConf

from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla
from verl.workers.actor.mt_opd import route_sampled_scores
from verl.workers.actor.stale_metrics import drift_chunk, pack_epoch, reduce_drift


def test_sampled_routing():
    scores = [torch.arange(6).reshape(3, 2) + 10 * i for i in range(3)]
    domains = ["math", "code", "if"]
    mask = torch.tensor([[1, 1], [1, 0], [1, 1]])
    labels = ["code", "if", "math"]
    actual = route_sampled_scores(scores, labels, domains, mask)
    assert actual.tolist() == [[10, 11], [22, 0], [4, 5]]
    for bad in (None, ["code", "if", "unknown"]):
        with pytest.raises(ValueError):
            route_sampled_scores(scores, bad, domains, mask)
    with pytest.raises(ValueError):
        route_sampled_scores([s.unsqueeze(-1) for s in scores], labels, domains, mask)


def test_sampled_stats():
    cfg = OmegaConf.create(dict(ppo_epochs=1, clip_ratio=0.2, clip_ratio_low=None, clip_ratio_high=None))
    old = torch.full((1, 2), -3.0)
    workers = []
    for valid, entropy in [([1, 1], [1, 2]), ([0, 1], [100, 3])]:
        mask = torch.tensor([valid])
        new = old + 0.5
        _, metrics = compute_policy_loss_vanilla(
            old, new, torch.tensor([[1.0, -1.0]]), mask, config=cfg, return_topk_clip_counts=True
        )
        inputs = dict(old_log_probs=old, response_mask=mask, domain_id=torch.tensor([0]))
        chunk = drift_chunk(inputs, new, mask, metrics["_topk_clip_counts"], torch.tensor([entropy]))
        workers.append([pack_epoch([chunk])])
    result = reduce_drift(workers, ["code", "if"], 0, cfg)
    prefix = "stale_diag/code/epoch_0/"
    assert result[prefix + "clipfrac_2d"] == result["actor/pg_clipfrac"] == 1 / 3
    assert result[prefix + "clipfrac"] == 1
    assert result[prefix + "ppo_kl"] == -0.5
    assert result[prefix + "actor_entropy"] == 2
    assert "stale_diag/if/epoch_0/actor_entropy" not in result
