"""Sampled-token policy drift and vanilla Top-K clipping for MT-OPD.

Return one packed record per epoch via the existing DP DataProto collection.
The trainer pools valid tokens before computing quantiles or normalizing, so
unequal lengths, dynamic micro-batches and missing domains need no collective.
"""

import json
from pathlib import Path

import numpy as np
import torch

from verl.workers.actor.sampled_refresh import FIELDS


def encode_domains(labels, domains):
    indices = {name: i for i, name in enumerate(domains)}
    if len(indices) != len(domains):
        raise ValueError("MT-OPD diagnostic domains must be unique")
    # Preserve MT-OPD's uniform routing fallback for unknown domains.
    return torch.tensor([indices.get(str(label), -1) for label in labels], dtype=torch.long)


@torch.no_grad()
def drift_chunk(inputs, sampled_log_prob, active_mask, candidate_clips, entropy=None, refresh_sums=None):
    old = inputs["old_log_probs"]
    if old.ndim != 2 or old.shape != sampled_log_prob.shape or old.shape != active_mask.shape:
        raise ValueError("Expected aligned [batch, response_length] sampled-token log probabilities and mask")
    valid = inputs["response_mask"].bool()
    active = valid & active_mask.bool()
    ids = inputs["domain_id"]
    weights = inputs.get("domain_loss_weight")
    if weights is None:
        weights = torch.ones_like(ids, dtype=torch.float32)
    delta = sampled_log_prob.float() - old.float()
    # Monitor inactive IF on its original tokens without sending it through the loss.
    probe_sum = (-delta).masked_fill(~valid, 0).sum(-1)
    rows = torch.stack(
        [ids, weights.float().reshape(-1), valid.sum(-1), active.sum(-1), candidate_clips, probe_sum], dim=1
    )
    if entropy is not None:
        entropy_sum = entropy.float().masked_fill(~active, 0).sum(-1, keepdim=True)
        rows = torch.cat((rows, entropy_sum), dim=1)
    if refresh_sums is not None:
        if entropy is None or refresh_sums.shape != (len(rows), len(FIELDS)):
            raise ValueError("Missing entropy or invalid refresh diagnostics")
        rows = torch.cat((rows, refresh_sums), dim=1)
    return rows, delta, active


def pack_epoch(chunks):
    rows, deltas, masks = zip(*chunks, strict=True)
    # One transfer per epoch for the token data. No Top-K tensors go to the driver.
    return torch.cat(rows).cpu().numpy(), torch.cat(deltas)[torch.cat(masks)].cpu().numpy()


def reduce_drift(workers, domains, top_k, config):
    """Pool one shard per DP rank from DataProto.concat.

    clipfrac counts sampled ratios outside the clip interval, regardless of
    advantage sign. topk_clipfrac measures actual PPO clipping on candidates.
    ppo_kl is the signed sample mean of log p_old - log p_current.
    """
    low = config.clip_ratio if config.clip_ratio_low is None else config.clip_ratio_low
    high = config.clip_ratio if config.clip_ratio_high is None else config.clip_ratio_high
    cispo = config.get("policy_loss", {}).get("loss_mode") == "cispo_opd"
    metrics = {}
    total_clips = total_candidates = 0
    for epoch in range(config.ppo_epochs):
        records = [worker[epoch] for worker in workers]
        rows = np.concatenate([r[0] for r in records])
        delta = np.concatenate([r[1] for r in records]).astype(np.float64)
        token_domains = np.repeat(rows[:, 0], rows[:, 3].astype(np.int64))
        names = dict(enumerate(domains))
        if (rows[:, 0] < 0).any():
            names[-1] = "_unrouted"
        for idx, domain in names.items():
            selected = rows[rows[:, 0] == idx]
            token_delta = delta[token_domains == idx]
            n = token_delta.size
            prefix = f"stale_diag/{domain}/epoch_{epoch}"
            metrics[f"{prefix}/valid_tokens"] = n
            metrics[f"{prefix}/active_frac"] = n / max(1, int(selected[:, 2].sum()))
            if epoch == 0 and len(selected):
                metrics[f"stale_diag/{domain}/domain_weight_mean"] = float(selected[:, 1].mean())
            if int(selected[:, 2].sum()) > n:
                metrics[f"{prefix}/probe_kl"] = float(selected[:, 5].sum() / selected[:, 2].sum())
            if not n:
                continue  # Undefined statistics must not be mistaken for zero drift.
            ratios = np.exp(token_delta)
            metrics[f"{prefix}/ppo_kl"] = float(-token_delta.mean())
            metrics[f"{prefix}/clipfrac"] = float(((ratios < 1 - low) | (ratios > 1 + high)).mean())
            metrics[f"{prefix}/ratio_p95"] = float(np.quantile(ratios, 0.95))
            metrics[f"{prefix}/ratio_max"] = float(ratios.max())
            if cispo:
                total_clips += int(((ratios < 1 - low) | (ratios > 1 + high)).sum())
                total_candidates += n
                continue
            clips = int(selected[:, 4].sum())
            if top_k == 0:
                metrics[f"{prefix}/clipfrac_2d"] = clips / n
                metrics[f"{prefix}/actor_entropy"] = float(selected[:, 6].sum(dtype=np.float64) / n)
                if selected.shape[1] > 7:
                    sums = selected[:, 7:].sum(axis=0, dtype=np.float64)
                    for field, value in zip(FIELDS, sums, strict=True):
                        metrics[f"{prefix}/{field}"] = float(value / n)
            else:
                metrics[f"{prefix}/topk_clipfrac"] = clips / (n * top_k)
            total_clips += clips
            total_candidates += n * max(1, top_k)

    # Override the ordinary unweighted mean of micro-batch fractions.
    metrics["actor/pg_clipfrac"] = total_clips / max(1, total_candidates)
    return metrics


def append_step(path, step, metrics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps({"step": step, "data": metrics}, default=lambda x: x.item()) + "\n")
