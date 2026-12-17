"""Compose the local multi-teacher command without starting Ray or loading weights."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from verl.utils.config import validate_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("gpus", "overrides", "batch_size", "mini_batch_size"),
    [
        (1, [], 1, 1),
        (2, [], 2, 2),
        (
            4,
            [
                "actor_rollout_ref.actor.ppo_epochs=4",
                "actor_rollout_ref.actor.policy_loss.loss_mode=cispo_opd",
                "+actor_rollout_ref.actor.asym_reuse_domains=[if]",
                "+actor_rollout_ref.actor.asym_reuse_max_epochs=[1]",
            ],
            4,
            4,
        ),
        (
            8,
            [
                "data.train_batch_size=128",
                "actor_rollout_ref.actor.ppo_mini_batch_size=64",
            ],
            128,
            64,
        ),
    ],
)
def test_mt_opd_hydra_config(gpus, overrides, batch_size, mini_batch_size):
    domains = ["math", "code", "if"]
    cmd = ["bash", "scripts/local/mt_opd.sh", "--dry-run", "--gpus", str(gpus)]
    for domain in domains:
        cmd.extend(["--teacher", f"/models/{domain}"])
    cmd.extend(["--domains", ",".join(domains), "--", *overrides])
    output = subprocess.check_output(
        cmd, cwd=ROOT, env={"PATH": os.environ["PATH"]}, text=True
    )
    args = shlex.split(output.splitlines()[0])
    with initialize_config_dir(
        config_dir=str(ROOT / "training/verl/verl/trainer/config"), version_base=None
    ):
        cfg = compose(
            config_name="ppo_trainer",
            overrides=args[args.index("verl.trainer.main_ppo") + 1 :],
        )
    OmegaConf.resolve(cfg)

    assert cfg.actor_rollout_ref.rollout.reward_mode == "mt_opd"
    assert cfg.actor_rollout_ref.rollout.log_prob_top_k == 16
    assert cfg.actor_rollout_ref.rollout.top_k_strategy == "only_stu"
    assert cfg.mt_opd.teacher_domains == domains
    assert cfg.mt_opd.stale_metrics_path.endswith("/metrics.jsonl")
    assert cfg.mt_opd.n_additional_teachers == 2
    assert cfg.reward_model.model.path == "/models/math"
    assert cfg.reward_model.reward_kwargs.compute_true_reward is False
    assert cfg.reward_model.model.input_tokenizer is None
    assert cfg.reward_model.model.use_remove_padding is True
    assert cfg.reward_model.model.fsdp_config.param_offload is True
    assert cfg.trainer.val_before_train is False
    assert cfg.mt_reward_model_1.model.path == "/models/code"
    assert cfg.mt_reward_model_2.model.path == "/models/if"
    assert cfg.data.train_batch_size == batch_size
    assert cfg.actor_rollout_ref.actor.ppo_mini_batch_size == mini_batch_size
    assert gpus % cfg.actor_rollout_ref.rollout.tensor_model_parallel_size == 0
    validate_config(cfg, use_reference_policy=False, use_critic=False)


@pytest.mark.parametrize(
    ("tag", "unit", "domains"), [("p4b", "sample", ["if"]), ("p4c", "token", [])]
)
def test_factorial_preview(tag, unit, domains):
    cmd = ["bash", "scripts/local/ablation.sh", tag, "0,1,2,3", "--dry-run"]
    args = shlex.split(
        subprocess.check_output(cmd, cwd=ROOT, text=True).splitlines()[0]
    )
    with initialize_config_dir(
        config_dir=str(ROOT / "training/verl/verl/trainer/config"), version_base=None
    ):
        cfg = compose(
            config_name="ppo_trainer",
            overrides=args[args.index("verl.trainer.main_ppo") + 1 :],
        )
    OmegaConf.resolve(cfg)
    actor = cfg.actor_rollout_ref.actor
    assert actor.ppo_epochs == 4 and actor.policy_loss.loss_mode == "vanilla"
    assert actor.reuse_normalization == unit
    assert actor.get("asym_reuse_domains", []) == domains
    assert actor.ppo_micro_batch_size_per_gpu == 1 and actor.ppo_mini_batch_size == 8
    assert cfg.mt_opd.teacher_domains == ["math", "code", "if"]
    assert cfg.data.seed == 42 and cfg.data.max_response_length == 4096
    validate_config(cfg, use_reference_policy=False, use_critic=False)


@pytest.mark.parametrize(("epochs", "steps"), [(4, 48), (8, 24), (16, 12), (32, 6)])
def test_equal_update_preview(epochs, steps):
    tag = f"p5ep{epochs}_test"
    cmd = ["bash", "scripts/local/ablation.sh", tag, "0,1,2,3", "--dry-run"]
    args = shlex.split(subprocess.check_output(cmd, cwd=ROOT, text=True).splitlines()[0])
    with initialize_config_dir(
        config_dir=str(ROOT / "training/verl/verl/trainer/config"), version_base=None
    ):
        cfg = compose(
            config_name="ppo_trainer",
            overrides=args[args.index("verl.trainer.main_ppo") + 1 :],
        )
    OmegaConf.resolve(cfg)
    actor = cfg.actor_rollout_ref.actor
    assert cfg.trainer.total_training_steps == cfg.trainer.save_freq == steps
    assert cfg.trainer.default_local_dir == str(ROOT / "logs/p5/u384" / tag / "checkpoints")
    assert cfg.data.train_files == str(ROOT / ".cache/p5/natural.parquet")
    assert cfg.data.seed == 42 and not cfg.data.shuffle
    assert cfg.data.train_batch_size == 16 and cfg.actor_rollout_ref.rollout.n == 1
    assert cfg.data.max_response_length == 4096 and cfg.data.max_prompt_length == 1024
    assert actor.ppo_epochs == epochs and actor.ppo_mini_batch_size == 8
    assert steps * epochs * cfg.data.train_batch_size // actor.ppo_mini_batch_size == 384
    assert actor.policy_loss.loss_mode == "vanilla" and actor.opd_refresh_advantage
    assert not actor.get("asym_reuse_domains") and actor.get("reuse_normalization", "auto") == "auto"
    assert actor.optim.lr == 1.5e-6 and actor.optim.lr_scheduler_type == "constant"
    assert cfg.mt_opd.teacher_domains == ["math", "code", "if"]
    for teacher, domain in zip(
        [cfg.reward_model, cfg.mt_reward_model_1, cfg.mt_reward_model_2],
        ["Math", "Code", "IF"],
        strict=True,
    ):
        assert teacher.model.path == str(ROOT / f"models/Open-MOPD-SmolLM3-3B-RL-{domain}")
    validate_config(cfg, use_reference_policy=False, use_critic=False)
