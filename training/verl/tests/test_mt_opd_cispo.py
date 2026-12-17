"""CISPO-OPD gradients and asymmetric reuse, including uneven distributed batches."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.ppo.core_algos import get_policy_loss_fn
from verl.workers.actor import dp_actor
from verl.workers.actor.reuse import reuse_limits
from verl.workers.actor.stale_metrics import reduce_drift


def config(**extra):
    base = dict(
        clip_ratio=0.2,
        clip_ratio_low=None,
        clip_ratio_high=0.28,
        policy_loss={"loss_mode": "cispo_opd"},
        loss_agg_mode="token-mean",
        ppo_epochs=4,
        ppo_mini_batch_size=1,
        ppo_micro_batch_size_per_gpu=1,
        kl_loss_coef=0.0,
        entropy_coeff=0.0,
        use_dynamic_bsz=False,
        use_kl_loss=False,
        grad_clip=10.0,
    )
    return OmegaConf.create({**base, **extra})


@pytest.mark.parametrize("topk", [False, True])
def test_enumerated_reverse_kl(topk):
    logits = torch.tensor([[[1.0, 0.0, -1.0]]], dtype=torch.float64, requires_grad=True)
    lp = logits.log_softmax(-1)
    teacher = torch.tensor([[[0.3, 0.1, 0.6]]], dtype=lp.dtype).log()
    expected = torch.autograd.grad((lp.exp() * (lp - teacher)).sum(), logits, retain_graph=True)[0]
    adv = (teacher - lp) * lp.exp()
    if topk:
        args = dict(sampled_log_prob=lp[..., 1], sampled_old_log_prob=lp[..., 1].detach())
    else:
        # Enumerate the three actions, weighting each by its sampling probability.
        lp = lp.squeeze(0)
        adv = adv.squeeze(0) * 3
        args = {}
    loss, _ = get_policy_loss_fn("cispo_opd")(lp.detach(), lp, adv, torch.ones(lp.shape[:2]), config=config(), **args)
    loss.backward()
    torch.testing.assert_close(logits.grad, expected, atol=1e-6, rtol=0)


def test_sampled_clip_keeps_gradients():
    old = torch.full((1, 1, 2), -2.0)
    lp = (old + torch.tensor(1.5).log()).requires_grad_()
    args = (old, lp, torch.ones_like(lp), torch.ones(1, 1))
    vanilla, _ = get_policy_loss_fn("vanilla")(*args, config=config())
    assert not torch.autograd.grad(vanilla, lp)[0].any()
    with pytest.raises(ValueError, match="sampled-token"):
        get_policy_loss_fn("cispo_opd")(*args, config=config())
    for ratio, weight in [(1.5, 1.28), (0.1, 0.8), (1.0, 1.0)]:
        sampled = torch.tensor([[ratio]]).log().requires_grad_()
        loss, m = get_policy_loss_fn("cispo_opd")(
            *args, config=config(), sampled_log_prob=sampled, sampled_old_log_prob=torch.zeros_like(sampled)
        )
        grad, sample_grad = torch.autograd.grad(loss, (lp, sampled), allow_unused=True)
        assert sample_grad is None
        torch.testing.assert_close(grad, torch.full_like(lp, -weight))
        assert m["actor/pg_clipfrac"] == int(ratio != 1.0)


def test_config():
    assert not reuse_limits(config(), [])
    for names, caps in [(["if"], []), (["if"], [0]), (["other"], [1]), (["if", "if"], [1, 2])]:
        with pytest.raises(ValueError):
            reuse_limits(config(asym_reuse_domains=names, asym_reuse_max_epochs=caps), ["if"])


class Actor(dp_actor.DataParallelPPOActor):
    def __init__(self, distributed):
        self.config = config(asym_reuse_domains=["if"], asym_reuse_max_epochs=[1])
        self._opd_refresh_advantage = False
        self.actor_module = torch.nn.Embedding.from_pretrained(torch.zeros(3, 2), freeze=False)
        if distributed:
            self.actor_module = torch.nn.parallel.DistributedDataParallel(self.actor_module)
        self.actor_optimizer = torch.optim.SGD(self.actor_module.parameters(), lr=0.01)
        self.gradients = []

    def _forward_micro_batch(self, inputs, **kwargs):
        lp = self.actor_module(inputs["responses"]).log_softmax(-1)
        return None, lp[..., 1], None, lp

    def _optimizer_step(self):
        self.gradients.append(next(self.actor_module.parameters()).grad.clone())
        return super()._optimizer_step()


def run_actor(rank, distributed):
    actor = Actor(distributed)
    # The first mini-batch is IF-only on all ranks. The second has math only on rank 0.
    ids = torch.tensor([2, 0 if rank == 0 else 2])
    tokens = ids[:, None].repeat(1, 2)
    mask = torch.tensor([[1, 0], [1, 1]])
    old = torch.zeros(2, 2, 2).log_softmax(-1)
    adv = torch.zeros_like(old)
    adv[..., 0] = 1.0
    data = DataProto.from_dict(
        tensors=dict(
            responses=tokens,
            input_ids=tokens,
            position_ids=tokens,
            attention_mask=mask,
            response_mask=mask,
            old_log_probs=old[..., 1],
            student_top_k_log_probs=old,
            advantages=adv,
            domain_id=ids,
        ),
        meta_info=dict(
            temperature=1.0,
            mt_opd_track_drift=True,
            mt_opd_reuse_limits=reuse_limits(actor.config, ["math", "code", "if"]),
        ),
    )
    m = actor.update_policy(data)
    assert m["mt_opd/skipped_update_fraction"] == [0, 0, 1, 0, 1, 0, 1, 0]
    assert m["mt_opd/optimizer_updates_min"] == m["mt_opd/optimizer_updates_max"] == [5]
    from verl.utils.metric import reduce_metrics

    assert reduce_metrics({"mt_opd/skipped_update_fraction": m["mt_opd/skipped_update_fraction"]})[
        "mt_opd/skipped_update_fraction"
    ] == 3 / 8
    assert len(actor.gradients) == 5 and actor.gradients[0][2].abs().sum() > 0
    for grad in actor.gradients[2:]:
        assert torch.isfinite(grad).all() and not grad[2].any()
        assert 0.46 < grad[0, 1].item() < 0.51
    drift = reduce_drift([m["_mt_opd_drift"]], ["math", "code", "if"], 2, actor.config)
    assert drift["stale_diag/if/epoch_3/active_frac"] == 0.0
    assert drift["stale_diag/if/epoch_3/probe_kl"] > 0
    assert "stale_diag/if/epoch_3/ppo_kl" not in drift
    assert "stale_diag/if/epoch_0/topk_clipfrac" not in drift


def gloo_worker(rank, path):
    dist.init_process_group(
        "gloo", init_method="file://" + path, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        dp_actor.get_device_id = lambda: "cpu"
        run_actor(rank, True)
    finally:
        dist.destroy_process_group()


def test_asym_local(monkeypatch):
    monkeypatch.setattr(dp_actor, "get_device_id", lambda: "cpu")
    run_actor(0, False)


def test_gloo(tmp_path):
    mp.spawn(gloo_worker, args=(str(tmp_path / "gloo"),), nprocs=2)
