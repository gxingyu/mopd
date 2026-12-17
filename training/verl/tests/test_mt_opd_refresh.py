"""Regression tests for the teacher scores passed from the trainer to the actor."""

import pytest
import torch

from verl import DataProto
from verl.trainer.ppo.ray_trainer import _drop_teacher_intermediates
from verl.workers.actor.mt_opd import refresh_opd_advantage


@pytest.mark.parametrize("enabled", [False, True])
def test_actor_batch_keeps_routed_scores_only_for_refresh(enabled):
    teacher = torch.tensor([[[-0.5, -1.3]]])
    old = torch.tensor([[-0.8]])
    batch = DataProto.from_dict(
        tensors={
            "teacher_on_student_log_probs": teacher,
            "teacher_top_k_ids": torch.tensor([[[4, 7]]]),
            "teacher_entropy": torch.ones(1, 1),
            "old_log_probs": old,
            "domain_loss_weight": torch.tensor([2.0]),
        }
    )
    _drop_teacher_intermediates(batch, refresh_advantage=enabled)
    assert "teacher_top_k_ids" not in batch.batch
    assert "teacher_entropy" not in batch.batch
    assert ("teacher_on_student_log_probs" in batch.batch) == enabled
    torch.testing.assert_close(batch.batch["old_log_probs"], old)
    assert batch.batch["domain_loss_weight"].item() == 2.0
    if enabled:
        torch.testing.assert_close(batch.batch["teacher_on_student_log_probs"], teacher)


def test_refresh_uses_updated_student_and_masks_padding():
    teacher = torch.tensor([[[-1.2, -0.4], [-0.2, -1.9]]])
    old = torch.tensor([[[-0.8, -0.6], [-0.5, -1.0]]])
    current = torch.tensor([[[-0.9, -0.55], [-0.5, -1.0]]], requires_grad=True)
    mask = torch.tensor([[1, 0]])
    initial = refresh_opd_advantage(old, teacher, mask)
    updated = refresh_opd_advantage(current, teacher, mask)
    assert not updated.requires_grad
    assert not torch.equal(updated, initial)
    expected = (teacher - current) * current.softmax(-1) * mask.unsqueeze(-1)
    torch.testing.assert_close(updated, expected)


@pytest.mark.parametrize("enabled", [False, True])
def test_two_epoch_actor_refreshes_only_after_student_update(monkeypatch, enabled):
    """Exercise the actual actor key selection, PPO loss, and optimizer on CPU."""
    from omegaconf import OmegaConf

    from verl.workers.actor import dp_actor, stale_metrics

    monkeypatch.setattr(dp_actor, "get_device_id", lambda: "cpu")

    class TinyActor(dp_actor.DataParallelPPOActor):
        def __init__(self):
            self.config = OmegaConf.create(
                dict(
                    ppo_mini_batch_size=1,
                    ppo_micro_batch_size_per_gpu=1,
                    ppo_epochs=2,
                    kl_loss_coef=0.0,
                    use_kl_loss=False,
                    use_dynamic_bsz=False,
                    entropy_coeff=0.0,
                    loss_agg_mode="token-mean",
                    policy_loss={},
                    clip_ratio=0.2,
                    clip_ratio_low=None,
                    clip_ratio_high=None,
                    grad_clip=1.0,
                )
            )
            self._opd_refresh_advantage = enabled
            self._opd_reward_weight_mode = "student_p"
            self.actor_module = torch.nn.Embedding.from_pretrained(torch.zeros(1, 2), freeze=False)
            self.actor_optimizer = torch.optim.SGD(self.actor_module.parameters(), lr=0.1)

        def _forward_micro_batch(self, inputs, *, student_top_k_ids, **kwargs):
            logits = self.actor_module(inputs["responses"])
            lp = logits.log_softmax(-1).gather(-1, student_top_k_ids)
            return None, lp[..., 0], student_top_k_ids, lp

    tokens = torch.zeros(1, 1, dtype=torch.long)
    mask = torch.ones_like(tokens)
    old = torch.zeros(1, 1, 2).log_softmax(-1)
    teacher = torch.tensor([[[0.2, 0.8]]]).log()
    batch = DataProto.from_dict(
        tensors={
            "input_ids": tokens,
            "position_ids": tokens,
            "attention_mask": mask,
            "responses": tokens,
            "response_mask": mask,
            "old_log_probs": old[..., 0],
            "student_top_k_ids": torch.tensor([[[0, 1]]]),
            "student_top_k_log_probs": old,
            "teacher_on_student_log_probs": teacher,
            "advantages": refresh_opd_advantage(old, teacher, mask),
        },
        meta_info={"temperature": 1.0},
    )
    _drop_teacher_intermediates(batch, refresh_advantage=enabled)
    baseline = TinyActor()
    metrics = baseline.update_policy(batch)
    assert "_mt_opd_drift" not in metrics
    batch.batch["domain_id"] = torch.tensor([0])
    batch.meta_info["mt_opd_track_drift"] = True
    monitored = TinyActor()
    recorded = monitored.update_policy(batch)
    drift = stale_metrics.reduce_drift([recorded.pop("_mt_opd_drift")], ["math"], 2, monitored.config)
    assert recorded.pop("mt_opd/optimizer_updates_min") == [2]
    assert recorded.pop("mt_opd/optimizer_updates_max") == [2]
    assert recorded == metrics
    torch.testing.assert_close(monitored.actor_module.weight, baseline.actor_module.weight, rtol=0, atol=0)
    assert drift["stale_diag/math/epoch_0/ratio_max"] == 1
    # The sampled token is 0. Its probability falls while token 1's rises.
    assert drift["stale_diag/math/epoch_1/ratio_max"] < 1
    assert len(metrics["actor/grad_norm"]) == 2
    assert min(metrics["actor/grad_norm"]) > 0
    if enabled:
        assert metrics["mt_opd/m4_advantage_refreshed"] == [1.0, 1.0]
        assert metrics["mt_opd/m4_advantage_l1/epoch_0"] == [0.0]
        assert metrics["mt_opd/m4_advantage_l1/epoch_1"][0] > 0
    else:
        assert "mt_opd/m4_advantage_refreshed" not in metrics
