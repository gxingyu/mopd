"""Check synchronized U256 updates and domain-level metrics before evaluating."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import pyarrow.parquet as pq
import yaml


def audit(tag, partial=False):
    run = Path("logs/u256") / tag
    depth = int(tag.split("_")[0].removeprefix("u256r"))
    smoke = "_smoke" in tag
    steps = 1 if smoke else 256 // depth
    cfg = yaml.safe_load((run / "hydra/.hydra/config.yaml").read_text())
    actor = cfg["actor_rollout_ref"]["actor"]
    rollout = cfg["actor_rollout_ref"]["rollout"]
    assert actor["ppo_epochs"] == depth and actor["ppo_mini_batch_size"] == 16
    assert actor["policy_loss"]["loss_mode"] == "vanilla" and not actor.get(
        "opd_refresh_advantage"
    )
    assert actor["checkpoint"]["save_contents"] == ["model", "optimizer", "extra"]
    assert rollout["log_prob_top_k"] == 0 and rollout["n"] == 1
    assert (
        cfg["trainer"]["total_training_steps"] == cfg["trainer"]["save_freq"] == steps
    )
    assert cfg["data"]["train_batch_size"] == 16 and not cfg["data"]["shuffle"]
    assert cfg["data"]["max_response_length"] == (128 if smoke else 4096)
    domains = ["math", "code", "if"]
    assert (
        cfg["mt_opd"]["sampled_token"] and cfg["mt_opd"]["teacher_domains"] == domains
    )
    labels = pq.read_table(cfg["data"]["train_files"], columns=["domain"])[
        "domain"
    ].to_pylist()
    rows = [
        json.loads(s)
        for s in (run / "metrics.jsonl").read_bytes().splitlines(True)
        if s.endswith(b"\n")
    ]
    assert 0 < len(rows) <= steps
    counts = Counter()
    for i, row in enumerate(rows):
        m = row["data"]
        assert row["step"] == i + 1
        assert (
            m["mt_opd/optimizer_updates_min"]
            == m["mt_opd/optimizer_updates_max"]
            == depth
        )
        assert m["actor/lr"] == 1.5e-6 and math.isfinite(m["actor/grad_norm"])
        batch = Counter(labels[16 * i : 16 * i + 16])
        counts.update(batch)
        tokens = round(16 * m["response_length/mean"])
        for e in range(depth):
            total = 0
            for domain in domains:
                key = f"mt_opd/domain/{domain}/"
                assert m.get(key + "prompt_count", 0) == batch[domain]
                prefix = f"stale_diag/{domain}/epoch_{e}/"
                n = m[prefix + "valid_tokens"]
                assert n == round(
                    batch[domain] * m.get(key + "mean_response_length", 0)
                )
                total += n
                if n:
                    assert math.isfinite(m[prefix + "ppo_kl"])
                    assert 0 <= m[prefix + "clipfrac_2d"] <= 1
                    assert 0 <= m[prefix + "actor_entropy"] < 13
            assert total == tokens == m[f"mt_opd/epoch_{e}/active_tokens_per_update"]
    summary = dict(
        tag=tag, rollouts=len(rows), updates=len(rows) * depth, prompts=counts
    )
    if not partial:
        assert len(rows) == steps and int((run / "status").read_text()) == 0
        ckpt = run / f"checkpoints/global_step_{steps}"
        assert (ckpt / "data.pt").stat().st_size
        for kind in ("model", "optim", "extra_state"):
            for rank in range(4):
                assert (
                    (ckpt / "actor" / f"{kind}_world_size_4_rank_{rank}.pt")
                    .stat()
                    .st_size
                )
        summary["train_gpu_h"] = (
            int((run / "end").read_text()) - int((run / "start").read_text())
        ) / 900
        (ckpt / "updates.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    audit(args.tag, args.partial)
