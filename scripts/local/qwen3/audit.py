"""Gate evaluation on the actual rollout stream, optimizer steps and full checkpoint."""

import argparse
from collections import Counter
import hashlib
import json
import math

import numpy as np
import yaml

from prepare import OUT, RAW, STOPS, VIEW

BASE = OUT / "stage2"
DOMAINS = ["math", "code", "if"]


def records(file):
    with file.open("rb") as stream:
        return [json.loads(line) for line in stream if line.endswith(b"\n")]


def checkpoint(run, steps, r, *, consumed=None):
    import torch

    ckpt = run / "checkpoints" / f"global_step_{steps}"

    def read(path):
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)

    assert read(ckpt / "data.pt")["_num_yielded"] == (steps if consumed is None else consumed)
    for rank in range(4):

        def shard(kind):
            return ckpt / "actor" / f"{kind}_world_size_4_rank_{rank}.pt"

        assert shard("model").stat().st_size > 0
        extra = read(shard("extra_state"))
        assert {"cpu", "cuda", "numpy", "random"} <= extra["rng"].keys()
        assert extra["lr_scheduler"]["last_epoch"] == steps
        optim = read(shard("optim"))
        assert {int(v["step"]) for v in optim["state"].values()} == {steps * r}
    return ckpt


def audit(tag, partial=False):
    refresh = "_refresh" in tag
    balanced = "_b48" in tag
    size = 48 if balanced else 16
    run = BASE / tag
    r = int(tag.split("_")[0][1:])
    steps = 1 if "_smoke" in tag else (160 if balanced else 256) // r
    cfg = yaml.safe_load((run / "hydra/.hydra/config.yaml").read_text())
    ref = cfg["actor_rollout_ref"]
    a, ro = ref["actor"], ref["rollout"]
    assert ref["model"]["path"] == str(RAW["student"])
    assert (
        cfg["mt_opd"]["teacher_domains"] == DOMAINS and cfg["mt_opd"]["sampled_token"]
    )
    for role, key in zip(
        DOMAINS, ["reward_model", "mt_reward_model_1", "mt_reward_model_2"], strict=True
    ):
        teacher = cfg[key]["model"]
        assert (
            teacher["path"] == str(VIEW / role)
            and teacher["fsdp_config"]["param_offload"]
        )
    assert (
        a["ppo_epochs"] == r
        and a["ppo_mini_batch_size"] == cfg["data"]["train_batch_size"] == size
    )
    assert (
        not cfg["data"]["shuffle"]
        and cfg["data"]["apply_chat_template_kwargs"]["enable_thinking"] is False
    )
    assert (
        a["policy_loss"]["loss_mode"] == "vanilla"
        and bool(a.get("opd_refresh_advantage")) == refresh
    )
    assert (
        ro["n"] == 1
        and ro["log_prob_top_k"] == 0
        and ro["seed"] == 42
        and ro["stop_token_ids"] == STOPS
    )
    assert cfg["data"]["max_response_length"] == 8192 and ro["max_model_len"] == 9216
    assert cfg["trainer"]["total_training_steps"] == steps
    save = 32 // r if balanced and steps > 1 else steps
    assert cfg["trainer"]["save_freq"] == save
    assert bool(cfg["mt_opd"].get("mask_truncated")) == balanced
    source = VIEW / "stage2/manifest.json"
    if balanced:
        source = VIEW / "b48_mask" / ("smoke.json" if steps == 1 else "train.json")
        assert cfg["data"]["train_files"] == str(source.with_suffix(".parquet"))
        assert a["ppo_micro_batch_size_per_gpu"] == 1 and a["loss_agg_mode"] == "token-mean"
        assert cfg["algorithm"]["adv_estimator"] == "token_reward_direct"
    manifest = json.loads(source.read_text())
    attempts = records(run / "responses.jsonl")
    traces, consumed = [], []
    for j, trace in enumerate(attempts):
        assert trace["step"] == len(traces) + 1
        if balanced:
            assert Counter(x["domain"] for x in trace["rows"]) == dict.fromkeys(DOMAINS, 16)
            assert trace["skipped"] == all(x["hit_limit"] for x in trace["rows"])
            if trace["skipped"]:
                assert all(x["loss_tokens"] == 0 and x["tokens"] == 8192 and x["last_token"] not in STOPS
                           for x in trace["rows"])
                continue
        traces.append(trace)
        consumed.append(j + 1)
    metrics = records(run / "metrics.jsonl")
    assert 0 < len(metrics) <= len(traces) <= steps
    counts, tokens, hits, effective = Counter(), Counter(), Counter(), Counter()
    longest = 0
    for i, entry in enumerate(metrics):
        assert entry["step"] == traces[i]["step"] == i + 1
        m = entry["data"]
        assert (
            m["mt_opd/optimizer_updates_min"] == m["mt_opd/optimizer_updates_max"] == r
        )
        assert math.isfinite(m["actor/grad_norm"]) and m["actor/lr"] == 1.5e-6
        assert all(
            m[f"timing_s/compute_{name}_score"] > 0
            for name in ("rm", "mt_rm_1", "mt_rm_2")
        )
        batch = Counter()
        end = consumed[i] * size
        for row, src in zip(traces[i]["rows"], manifest[end-size:end], strict=True):
            assert row["domain"] == src["domain"]
            assert (
                row["prompt_hash"]
                == hashlib.sha256(
                    np.asarray(src["prompt_ids"], dtype="<i8").tobytes()
                ).hexdigest()
            )
            if refresh:
                assert len(row["response_hash"]) == 64
            n = row["tokens"]
            assert 0 < n <= 8192 and (n == 8192 or row["last_token"] in STOPS)
            assert row["hit_limit"] == (n == 8192 and row["last_token"] not in STOPS)
            d = row["domain"]
            counts[d] += 1
            tokens[d] += n
            hits[d] += row["hit_limit"]
            valid = 0 if balanced and row["hit_limit"] else n
            if balanced:
                assert row["loss_tokens"] == valid
            batch[d] += valid
            effective[d] += valid
            longest = max(longest, n)
        if balanced:
            assert m["mt_opd/loss_tokens"] == sum(batch.values())
            assert m["mt_opd/masked_trajectories"] == sum(x["hit_limit"] for x in traces[i]["rows"])
        for e in range(r):
            assert (
                sum(batch.values())
                == m[f"mt_opd/epoch_{e}/active_tokens_per_update"]
                > 0
            )
            for d in DOMAINS:
                key = f"stale_diag/{d}/epoch_{e}/"
                assert m[key + "valid_tokens"] == batch[d]
                if batch[d]:
                    assert math.isfinite(m[key + "ppo_kl"])
                    if refresh:
                        assert math.isclose(
                            m[key + "signed_change"],
                            m[key + "ppo_kl"],
                            abs_tol=2e-6,
                            rel_tol=2e-6,
                        )
                        assert math.isclose(
                            m[key + "refresh_clip"],
                            m[key + "clipfrac_2d"],
                            abs_tol=1e-7,
                        )
                        assert 0 <= m[key + "gradient_flip"] <= m[key + "flip"] <= 1
                        assert math.isfinite(m[key + "abs_change"])
                        if e == 0:
                            assert m[key + "abs_change"] < 1e-6
                    assert (
                        0 <= m[key + "clipfrac_2d"] <= 1
                        and 0 <= m[key + "actor_entropy"] < 13
                    )
            if refresh and e == 1:
                assert any(
                    m[f"stale_diag/{d}/epoch_1/abs_change"] > 0
                    for d in DOMAINS
                    if batch[d]
                )
    summary = dict(
        tag=tag,
        rollouts=len(metrics),
        updates=len(metrics) * r,
        prompts=counts,
        tokens=tokens,
        hit_limit=hits,
        longest=longest,
    )
    if balanced:
        summary.update(loss_tokens=effective, attempts=consumed[len(metrics)-1])
    if not partial:
        assert len(metrics) == steps and int((run / "status").read_text()) == 0
        if balanced and steps == 1:
            assert sum(hits.values()) > 0, "Smoke batch must exercise truncation"
        for s in range(save, steps + 1, save):
            ckpt = checkpoint(run, s, r, consumed=consumed[s - 1])
        summary["train_gpu_h"] = (
            int((run / "end").read_text()) - int((run / "start").read_text())
        ) / 900
        (ckpt / "updates.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.tag, args.partial)))
