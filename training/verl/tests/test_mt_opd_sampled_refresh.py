"""The 2D update is a detached reward and diagnostics match actual PPO derivatives."""

import pytest
import torch
from omegaconf import OmegaConf

from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla
from verl.workers.actor.sampled_refresh import FIELDS, refresh_sampled, refresh_stats
from verl.workers.actor.stale_metrics import drift_chunk, pack_epoch, reduce_drift


def test_recompute_from_original():
    old = torch.tensor([[0.2, 0.2, 0.2]]).log()
    teacher = torch.tensor([[0.21, 0.19, 0.3]]).log()
    fixed = (teacher - old).requires_grad_()
    mask = torch.tensor([[1, 1, 0]])
    torch.testing.assert_close(refresh_sampled(fixed, old, old, mask), fixed * mask)
    current = torch.tensor([[0.22, 0.18, float("nan")]]).log().requires_grad_()
    new = refresh_sampled(fixed, old, current, mask)
    assert not new.requires_grad and new[0, 0] < 0 < new[0, 1] and new[0, 2] == 0
    torch.testing.assert_close(new[:, :2], (teacher - current)[:, :2])
    torch.testing.assert_close(fixed, teacher - old)
    with pytest.raises(ValueError):
        refresh_sampled(fixed.unsqueeze(2), old, current, mask)


def test_directions_against_autograd():
    cfg = OmegaConf.create(
        dict(ppo_epochs=1, clip_ratio=0.2, clip_ratio_low=None, clip_ratio_high=None, clip_ratio_c=3.0)
    )
    old = torch.full((2, 11), -25.0)
    current = (old + torch.tensor([0.0, 0.1, -0.1, 0.3, -0.4, 1.6, -2.0, -21.0, 21.0, 0.4, -0.2])).requires_grad_()
    fixed = torch.tensor([[0.0, 0.05, -0.05, 0.15, -0.1, -0.4, 0.3, -0.1, 0.1, 1.0, -0.4], [-1.0] * 11])
    mask = torch.ones_like(old)
    mask[1] = 0
    new = refresh_sampled(fixed, old, current, mask)
    sums = refresh_stats(fixed, new, old, current, mask, cfg)
    assert not sums[1].any()
    vals = dict(zip(FIELDS, sums.sum(0), strict=True))
    grads = []
    for label, adv in [("fixed", fixed), ("refresh", new)]:
        loss, m = compute_policy_loss_vanilla(old, current, adv, mask, config=cfg, return_topk_clip_counts=True)
        grads.append(torch.autograd.grad(loss, current)[0])
        assert vals[label + "_clip"] == m["_topk_clip_counts"].sum()
        assert vals[label + "_dual"].item() == pytest.approx(m["actor/pg_clipfrac_lower"] * mask.sum().item())
    a, b = grads
    assert vals["gradient_flip"] == (a * b < 0).sum() > 0
    assert vals["gradient_on"] == ((a == 0) & (b != 0)).sum()
    assert vals["gradient_off"] == ((a != 0) & (b == 0)).sum()
    workers = []
    for i in range(2):
        inputs = dict(old_log_probs=old[i : i + 1], response_mask=mask[i : i + 1], domain_id=torch.tensor([i]))
        chunk = drift_chunk(
            inputs,
            current[i : i + 1],
            mask[i : i + 1],
            m["_topk_clip_counts"][i : i + 1],
            mask[i : i + 1],
            sums[i : i + 1],
        )
        workers.append([pack_epoch([chunk])])
    out = reduce_drift(workers, ["math", "if"], 0, cfg)
    p = "stale_diag/math/epoch_0/"
    assert out[p + "signed_change"] == pytest.approx(out[p + "ppo_kl"], abs=1e-6)
    assert out[p + "flip"] == pytest.approx(vals["flip"].item() / 11)
    assert "stale_diag/if/epoch_0/flip" not in out
