"""Audit the P5 training logs and compare the four 384-update checkpoints."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import yaml

TRAIN = Path("logs/p5/u384")
EVAL = Path("logs/p2")
DEPTHS = (4, 8, 16, 32)
DOMAINS = ("math", "code", "if")
DATA = Path(".cache/p5/natural.parquet")


def check_config(path, depth):
    cfg = yaml.safe_load((path / "hydra/.hydra/config.yaml").read_text())
    actor = cfg["actor_rollout_ref"]["actor"]
    trainer = cfg["trainer"]
    assert actor.pop("ppo_epochs") == depth and actor["ppo_mini_batch_size"] == 8
    assert (
        actor["policy_loss"]["loss_mode"] == "vanilla"
        and actor["opd_refresh_advantage"]
    )
    assert (
        not actor.get("asym_reuse_domains")
        and actor.get("reuse_normalization", "auto") == "auto"
    )
    assert (
        trainer.pop("total_training_steps") == trainer.pop("save_freq") == 192 // depth
    )
    assert (
        trainer["n_gpus_per_node"] == 4
        and cfg["actor_rollout_ref"]["rollout"]["n"] == 1
    )
    assert cfg["data"]["train_batch_size"] == 16 and not cfg["data"]["shuffle"]
    assert Path(cfg["data"]["train_files"]) == DATA.resolve()
    assert cfg["mt_opd"]["teacher_domains"] == list(DOMAINS)
    assert trainer.pop("experiment_name") == path.name
    assert Path(trainer.pop("default_local_dir")) == path.resolve() / "checkpoints"
    assert (
        Path(cfg["mt_opd"].pop("stale_metrics_path"))
        == path.resolve() / "metrics.jsonl"
    )
    trainer["data_proto_dump"].pop("dir")
    return cfg


def elapsed(path):
    return int((path / "end").read_text()) - int((path / "start").read_text())


def audit(path, depth, prompts, final):
    rows = [
        json.loads(s)
        for s in (path / "metrics.jsonl").read_bytes().splitlines(keepends=True)
        if s.endswith(b"\n")
    ]
    assert 0 < len(rows) <= 192 // depth
    totals = Counter()
    drift = {d: [Counter() for _ in range(depth)] for d in DOMAINS}
    for i, row in enumerate(rows):
        m = row["data"]
        assert row["step"] == m["training/global_step"] == i + 1
        updates = m["mt_opd/optimizer_updates_min"]
        assert updates == m["mt_opd/optimizer_updates_max"] == 2 * depth, (
            path,
            i,
            updates,
        )
        assert m["mt_opd/m4_advantage_refreshed"] == 1 and m["actor/lr"] == 1.5e-6
        assert 0 < m["actor/grad_norm"] < math.inf
        assert all(math.isfinite(x) for x in m.values() if isinstance(x, float)), (
            path,
            i,
        )
        counts = Counter(prompts[i * 16 : (i + 1) * 16])
        clips = tokens = 0
        for domain in DOMAINS:
            prefix = f"mt_opd/domain/{domain}/"
            assert m.get(prefix + "prompt_count", 0) == counts[domain]
            n = round(m.get(prefix + "mean_response_length", 0) * counts[domain])
            assert (n > 0) == (counts[domain] > 0)
            tokens += n
            for e, block in enumerate(drift[domain]):
                p = f"stale_diag/{domain}/epoch_{e}/"
                assert m[p + "valid_tokens"] == n and m[p + "active_frac"] == int(n > 0)
                if not n:
                    assert p + "ppo_kl" not in m
                    continue
                block["valid_tokens"] += n
                for key in ("ppo_kl", "clipfrac", "topk_clipfrac"):
                    block[key] += n * m[p + key]
                clips += round(16 * n * m[p + "topk_clipfrac"])
        assert tokens == round(m["response_length/mean"] * 16)
        assert math.isclose(
            clips / (16 * depth * tokens), m["actor/pg_clipfrac"], abs_tol=1e-7
        )
        totals.update(
            updates=int(updates),
            responses=16,
            response_tokens=tokens,
            response_token_passes=tokens * depth,
            capped=round(m["response_length/clip_ratio"] * 16),
        )
        for key in ("step", "gen", "reward", "update_actor", "save_checkpoint"):
            totals[key + "_s"] += m.get("timing_s/" + key, 0)
    for blocks in drift.values():
        for block in blocks:
            for key in block.keys() - {"valid_tokens"}:
                block[key] /= block["valid_tokens"]
    result = dict(
        steps=len(rows),
        **totals,
        drift=drift,
        step_gpu_h=totals["step_s"] / 900,
        updates_per_h=totals["updates"] * 3600 / totals["step_s"],
    )
    if final:
        assert totals["updates"] == 384 and (path / "status").read_text().strip() == "0"
        assert int(
            (path / "checkpoints/latest_checkpointed_iteration.txt").read_text()
        ) == len(rows)
        log = (path / "train.log").read_text(errors="replace")
        assert "grad_norm is not finite" not in log
        result["micro_batches_logged"] = log.count("Advantages shape:")
        result["wall_gpu_h"] = elapsed(path) * 4 / 3600
    return result


def evaluation(tags):
    from compare import paired, read, summarize
    from factorial import outcomes

    result = {}
    for domain in DOMAINS:
        frames = {tag: read(tag, domain) for tag in tags}
        result[domain] = {tag: summarize(f) for tag, f in frames.items()}
        for tag, f in frames.items():
            result[domain][tag]["mean_tokens"] = float(f.tokens.mean())
            if domain == "code":
                result[domain][tag]["status"] = f.status.value_counts().to_dict()
        data = {tag: outcomes(f, domain) for tag, f in frames.items()}
        for metric in data[tags[0]]:
            if metric.endswith("_length"):
                continue
            scores = {t: f.assign(score=data[t][metric]) for t, f in frames.items()}
            if metric != domain:
                result[metric] = {t: summarize(f) for t, f in scores.items()}
            # Include every pair, so comparisons with ep8 use the same question strata.
            for i, tag in enumerate(tags[1:], start=1):
                for base in tags[:i]:
                    result[metric][f"{tag}_vs_{base}"] = paired(
                        scores[base], scores[tag]
                    )
            print(
                metric,
                " ".join(f"{t}={result[metric][t]['accuracy']:.2f}" for t in tags),
            )
    result["eval_gpu_h"] = {t: elapsed(EVAL / t) * 4 / 3600 for t in tags}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--final", action="store_true", help="Require all four completed runs"
    )
    parser.add_argument(
        "--eval", action="store_true", help="Also check and compare the paired scores"
    )
    args = parser.parse_args()
    prompts = pq.read_table(DATA, columns=["domain"])["domain"].to_pylist()
    train = {}
    cfg = None
    for depth in DEPTHS:
        path = TRAIN / f"p5ep{depth}"
        if not (args.final or args.eval) and not (path / "metrics.jsonl").exists():
            continue
        current = check_config(path, depth)
        assert cfg is None or cfg == current, (
            f"Unexpected configuration difference for {path}"
        )
        cfg = current
        r = audit(path, depth, prompts, args.final or args.eval)
        train[path.name] = r
        print(
            path.name,
            r["steps"],
            "steps",
            r["updates"],
            "updates",
            round(r["step_gpu_h"], 3),
            "step GPU h",
            "last epoch KL",
            {d: round(v[-1]["ppo_kl"], 6) for d, v in r["drift"].items()},
        )
    if args.final or args.eval:
        (TRAIN / "training.json").write_text(json.dumps(train, indent=2) + "\n")
    if args.eval:
        (TRAIN / "paired.json").write_text(
            json.dumps(evaluation(list(train)), indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
