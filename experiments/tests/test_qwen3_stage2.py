"""Stage two configuration and global response diagnostics, without a GPU."""

import shlex
import subprocess
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

from verl.utils.config import omega_conf_to_dataclass, validate_config
from verl.workers.actor.mt_opd import sampled_response_trace
from verl.workers.rollout.seed import ranked_rollout_seed

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "tag",
    [
        "r2_smoke",
        "r1_b48_smoke",
        "r2_b48_smoke",
        "r1_b48",
        "r2_b48",
        "r1",
        "r2",
        "r4",
        "r8",
        "r16",
        "r32",
        "r64",
        "r128",
        "r256",
        "r2_refresh_smoke",
        "r32_refresh",
        "r64_refresh",
        "r128_refresh",
        "r256_refresh",
    ],
)
def test_train_config(tag):
    r = int(tag.split("_")[0][1:])
    cards = "0,1,2,3" if r in (1, 32, 64) or "_" in tag else "4,5,6,7"
    cmd = subprocess.check_output(
        ["bash", "scripts/local/qwen3/train.sh", tag, cards, "--dry-run"],
        text=True,
        cwd=ROOT,
    )
    print(cmd)
    args = shlex.split(cmd.splitlines()[0])
    with initialize_config_dir(
        config_dir=str(ROOT / "training/verl/verl/trainer/config"), version_base=None
    ):
        cfg = compose(
            config_name="ppo_trainer",
            overrides=args[args.index("verl.trainer.main_ppo") + 1 :],
        )
    OmegaConf.resolve(cfg)
    validate_config(cfg, use_reference_policy=False, use_critic=False)
    balanced = "_b48" in tag
    steps = 1 if "_smoke" in tag else (160 if balanced else 256) // r
    assert cfg.trainer.total_training_steps == steps
    assert cfg.trainer.save_freq == (32 // r if balanced and steps > 1 else steps)
    assert bool(cfg.mt_opd.get("mask_truncated")) == balanced
    assert cfg.data.apply_chat_template_kwargs.enable_thinking is False
    split = "smoke" if balanced and "_smoke" in tag else "train"
    folder = "b48_mask" if balanced else "stage2"
    assert cfg.data.train_files == str(ROOT / ".cache/qwen3" / folder / f"{split}.parquet")
    assert not cfg.data.shuffle and cfg.data.seed == 42
    assert cfg.mt_opd.sampled_token and cfg.mt_opd.teacher_domains == [
        "math",
        "code",
        "if",
    ]
    for domain, teacher in zip(
        cfg.mt_opd.teacher_domains,
        [cfg.reward_model, cfg.mt_reward_model_1, cfg.mt_reward_model_2],
        strict=True,
    ):
        assert teacher.model.path == str(ROOT / ".cache/qwen3" / domain)
        assert teacher.model.fsdp_config.param_offload
    assert cfg.actor_rollout_ref.model.path == str(ROOT / "models/qwen3/Qwen3-1.7B")
    a = cfg.actor_rollout_ref.actor
    assert (
        a.ppo_epochs == r
        and a.ppo_mini_batch_size == cfg.data.train_batch_size == (48 if balanced else 16)
        and a.ppo_micro_batch_size_per_gpu == 1
    )
    assert (
        a.optim.lr == 1.5e-6
        and a.optim.lr_scheduler_type == "constant"
        and a.grad_clip == 1
    )
    assert (
        a.clip_ratio == 0.2
        and a.policy_loss.loss_mode == "vanilla"
        and a.loss_agg_mode == "token-mean"
    )
    assert (
        bool(a.get("opd_refresh_advantage")) == ("_refresh" in tag)
        and a.entropy_coeff == 0
        and not a.use_kl_loss
    )
    ro = cfg.actor_rollout_ref.rollout
    with open_dict(ro):
        assert ro.pop("reward_mode") == "mt_opd"
    ro = omega_conf_to_dataclass(ro)
    assert (
        ro.log_prob_top_k == 0 and ro.n == 1 and ro.stop_token_ids == [151645, 151643]
    )
    assert (ro.temperature, ro.top_k, ro.top_p, ro.repetition_penalty) == (1, -1, 1, 1)
    assert (ro.prompt_length, ro.response_length, ro.max_model_len) == (
        1024,
        8192,
        9216,
    )
    assert [ranked_rollout_seed(ro.seed, i) for i in range(4)] == [42, 43, 44, 45]


def test_response_trace():
    batch = dict(
        prompts=torch.ones(3, 1),
        attention_mask=torch.ones(3, 4),
        responses=torch.tensor(
            [[1, 151645, 151643], [151643, 151643, 151643], [1, 2, 3]]
        ),
        response_mask=torch.tensor([[1, 1, 0], [1, 0, 0], [1, 1, 1]]),
    )

    def trace():
        return sampled_response_trace(batch, ["math", "math", "if"], [151645, 151643])

    assert [(r["tokens"], r["last_token"], r["hit_limit"]) for r in trace()] == [
        (2, 151645, False),
        (1, 151643, False),
        (3, 3, True),
    ]
    batch["response_mask"][1, 1] = 1
    with pytest.raises(ValueError):
        trace()
    batch["response_mask"].zero_()
    with pytest.raises(ValueError):
        trace()


def test_extended_pairing(monkeypatch):
    """Keep repetitions together, weight IF suites equally, and exclude LCB v5."""
    import pandas as pd

    monkeypatch.syspath_prepend(str(ROOT / "scripts/local/qwen3"))
    import stage2_summary as summary

    tags = ["student", "r1", "r32", "r64", "r64_refresh"]
    frames = {tag: {} for tag in tags}
    for source, (n, k) in summary.SETS.items():
        for tag in tags:
            row = {key: 0 for key in summary.KEY + summary.FIELDS}
            data = pd.DataFrame([row] * (n * k))
            if tag == "r64" and source.startswith("math/"):
                data["score"] = [1, 0, 0, 0, 0, 0, 0, 0] * n
            else:
                data["score"] = int(
                    tag == "r32"
                    or (
                        tag == "r64"
                        and source
                        in ("if/ifbench_test_aligned", "code/livecodebench_v5")
                    )
                )
            frames[tag][source] = data

    pairs = summary.paired(frames, tags, repeats=25)
    vals = pairs["r64"]
    change = pairs["r64_refresh"]["macro"]
    assert change["vs_fixed"] == pytest.approx(-62.5 / 3)
    assert change["ci95_fixed"] == pytest.approx([-62.5 / 3] * 2)
    assert vals["aime"]["score"] == 12.5 and vals["aime_pass"]["score"] == 100
    assert vals["macro"]["score"] == pytest.approx(62.5 / 3)
    assert vals["macro"]["ci95"] == pytest.approx([62.5 / 3] * 2)
    assert vals["macro"]["ci95_r32"] == pytest.approx([62.5 / 3 - 100] * 2)
    frames["r64"]["math/aime24"].loc[0, "seed"] = 7
    with pytest.raises(AssertionError):
        summary.paired(frames, tags, repeats=25)
