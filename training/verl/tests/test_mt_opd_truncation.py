"""Whole-row masking for sampled OPD, including boundary EOS and empty shards."""
import pytest
import torch
from omegaconf import OmegaConf

from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla, compute_token_reward_direct_advantage
from verl.utils.torch_functional import get_response_mask
from verl.workers.actor.mt_opd import completed_response_mask, route_sampled_scores
from verl.workers.actor.reuse import global_scale

STOPS = [151645, 151643]


@pytest.mark.parametrize("epochs", [1, 2])
def test_truncation_gradients(epochs):
    responses = torch.ones(3, 8192, dtype=torch.long)
    responses[0, 2] = STOPS[0]
    responses[1, -1] = STOPS[1]
    raw = get_response_mask(responses, STOPS)
    mask = completed_response_mask(responses, raw, STOPS, 8192)
    assert raw.sum(-1).tolist() == [3, 8192, 8192]
    assert mask.sum(-1).tolist() == [3, 8192, 0]
    domains = ["math", "code", "if"]
    scores = [torch.full_like(raw, v, dtype=torch.float) for v in (1, 2, 9999)]
    routed = route_sampled_scores(scores, domains, domains, mask)
    adv, _ = compute_token_reward_direct_advantage(routed, mask)
    assert routed[2].count_nonzero() == adv[2].count_nonzero() == 0
    cfg = OmegaConf.create(dict(ppo_epochs=epochs, clip_ratio=0.2, clip_ratio_low=None, clip_ratio_high=None))
    for epoch in range(epochs):
        old = torch.full_like(adv, -2.)
        new = (old + 0.01 * epoch).requires_grad_()
        # Even an artificial large nonzero advantage must have zero gradient on dropped rows.
        adv[2] = 10000
        loss, _ = compute_policy_loss_vanilla(old, new, adv, mask, config=cfg)
        grad = torch.autograd.grad(loss, new)[0]
        assert torch.isfinite(grad).all() and grad[2].count_nonzero() == 0
        expected = -(new.detach() - old).exp() * adv * mask / 8195
        torch.testing.assert_close(grad, expected, atol=1e-10, rtol=1e-5)


def test_empty_shard_and_global_count(monkeypatch):
    responses = torch.ones(2, 8192, dtype=torch.long)
    raw = get_response_mask(responses, STOPS)
    mask = completed_response_mask(responses, raw, STOPS, 8192)
    assert not mask.any()
    assert global_scale({"response_mask": mask}, [], "cpu", "token") == (0., 0)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda count, op: count.add_(91))
    assert global_scale({"response_mask": mask}, [], "cpu", "token") == (4 / 91, 91)
    with pytest.raises(ValueError):
        completed_response_mask(responses, mask, STOPS, 8192)
    with pytest.raises(ValueError):
        completed_response_mask(responses, raw, STOPS, 4096)
