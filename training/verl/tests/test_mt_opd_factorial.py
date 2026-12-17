"""Check the actual accumulated actor gradient for all four factorial cells."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf

from verl import DataProto
from verl.workers.actor import dp_actor
from verl.workers.actor.reuse import normalization_unit


class ProbeActor(dp_actor.DataParallelPPOActor):
    def __init__(self, mode, micro):
        self.config = OmegaConf.create(
            dict(
                ppo_mini_batch_size=2,
                ppo_micro_batch_size_per_gpu=micro,
                ppo_epochs=4,
                reuse_normalization=mode,
                kl_loss_coef=0.0,
                use_kl_loss=False,
                use_dynamic_bsz=False,
                entropy_coeff=0.0,
                loss_agg_mode="token-mean",
                policy_loss={"loss_mode": "vanilla"},
                clip_ratio=0.2,
                clip_ratio_low=0.2,
                clip_ratio_high=0.2,
                grad_clip=10.0,
            )
        )
        self._opd_refresh_advantage = False
        module = torch.nn.Embedding.from_pretrained(torch.zeros(3, 2), freeze=False)
        self.actor_module = torch.nn.parallel.DistributedDataParallel(module)
        # Hold the policy fixed so that gradients isolate the averaging weights.
        self.actor_optimizer = torch.optim.SGD(self.actor_module.parameters(), lr=0.0)
        self.gradients = []

    def _forward_micro_batch(self, inputs, **kwargs):
        lp = self.actor_module(inputs["responses"]).log_softmax(-1)
        return None, lp[..., 1], None, lp

    def _optimizer_step(self):
        self.gradients.append(next(self.actor_module.parameters()).grad[:, 1].clone() * 2)
        return super()._optimizer_step()


def check(rank, mode, block_if, expected, micro, split):
    actor = ProbeActor(mode, micro)
    # Math length 1, code length 3, IF lengths 2 and 2. Either all IF on
    # one rank or one IF per rank. Both layouts must give identical results.
    ids = torch.tensor([0, 1, 2, 2])
    masks = torch.tensor([[1, 0, 0], [1, 1, 1], [1, 1, 0], [1, 1, 0]])
    select = slice(rank, None, 2) if split else slice(rank * 2, rank * 2 + 2)
    ids = ids[select]
    mask = masks[select]
    tokens = ids[:, None].repeat(1, 3)
    old = torch.zeros(2, 3, 2).log_softmax(-1)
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
        meta_info=dict(temperature=1.0, mt_opd_reuse_limits={2: 1} if block_if else {}),
    )
    m = actor.update_policy(data)
    assert len(actor.gradients) == 4
    # In production the micro batch is 1. For a two-row micro batch the
    # unmodified epoch 0 averages tokens inside each rank, also with IF enabled.
    if micro == 1:
        torch.testing.assert_close(actor.gradients[0], torch.tensor([0.25, 0.25, 0.5]), rtol=0, atol=0)
    for e in range(1, 4):
        torch.testing.assert_close(actor.gradients[e], torch.tensor(expected), rtol=0, atol=0)
        if mode != "auto":
            key = f"mt_opd/epoch_{e}/active_{mode}s"
            assert m[key + "_per_update"] == m[key + "_min"] == [2 if mode == "sample" else 8]


def check_sampled(rank, empty=False):
    actor = ProbeActor("auto", 1)
    ids = torch.full((2, 3), rank)
    mask = torch.tensor([[1, 0, 0], [1, 1, 1]]) * (rank if not empty else 0)
    data = DataProto.from_dict(
        tensors=dict(
            responses=ids, input_ids=ids, position_ids=ids, attention_mask=mask,
            response_mask=mask, old_log_probs=torch.zeros(2, 3, 2).log_softmax(-1)[..., 1],
            advantages=-torch.ones(2, 3),
        ),
        meta_info=dict(temperature=1.0, sampled_mt=True),
    )
    metrics = actor.update_policy(data)
    assert len(actor.gradients) == (0 if empty else 4)
    for gradient in actor.gradients:
        torch.testing.assert_close(gradient, torch.tensor([0., 1., 0.]))
    assert metrics["mt_opd/epoch_0/active_tokens_min"] == [0 if empty else 4]


def worker(rank, path):
    dist.init_process_group(
        "gloo", init_method="file://" + path, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        dp_actor.get_device_id = lambda: "cpu"
        check_sampled(rank)
        check_sampled(rank, empty=True)
        for split in (False, True):
            check(rank, "auto", False, [0.25, 0.25, 0.5], 1, split)
            for micro in (1, 2):
                check(rank, "sample", True, [0.5, 0.5, 0.0], micro, split)
                check(rank, "token", False, [0.125, 0.375, 0.5], micro, split)
                check(rank, "auto", True, [0.25, 0.75, 0.0], micro, split)
    finally:
        dist.destroy_process_group()


def test_gloo_factorial(tmp_path):
    mp.spawn(worker, args=(str(tmp_path / "ddp"),), nprocs=2)


def test_first_epoch_and_invalid_mode():
    for mode in ("auto", "sample", "token"):
        assert normalization_unit(mode, 0, []) is None
    with pytest.raises(ValueError):
        normalization_unit("samples", 1, [])
