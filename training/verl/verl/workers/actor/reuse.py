"""Optional MT-OPD domain limits and global sample or token normalization."""

import torch.distributed as dist


def reuse_limits(config, domains):
    names = config.get("asym_reuse_domains", [])
    limits = config.get("asym_reuse_max_epochs", [])
    if isinstance(names, str) or isinstance(limits, str) or len(names) != len(limits) or len(set(names)) != len(names):
        raise ValueError("Expected matching reuse lists with unique domains")
    if names and config.loss_agg_mode != "token-mean":
        raise ValueError("Asymmetric reuse requires token-mean loss")
    result = {}
    for name, limit in zip(names, limits, strict=True):
        if name not in domains or type(limit) is not int or limit < 1:
            raise ValueError("Expected a known MT-OPD domain and a positive integer epoch limit")
        result[domains.index(name)] = limit
    return result


def active_mask(inputs, blocked):
    mask = inputs["response_mask"]
    for idx in blocked:
        mask = mask * (inputs["domain_id"] != idx).unsqueeze(-1)
    if "format_mask" in inputs:
        mask = mask * inputs["format_mask"].reshape(-1, 1)
    return mask


def normalization_unit(mode, epoch, blocked):
    """Leave the first pass and the default G1/G3 behaviour untouched."""
    if mode not in ("auto", "sample", "token"):
        raise ValueError("reuse_normalization must be auto, sample or token")
    if epoch and mode != "auto":
        return mode
    return "token" if blocked else None


def active_count(mask, unit):
    if unit == "sample":
        return mask.bool().any(dim=-1).sum()
    return mask.sum()


def global_scale(batch, blocked, device, unit):
    """Return DP world size / global active count, plus the count for auditing."""
    count = active_count(active_mask(batch, blocked), unit).to(device)
    world = 1
    if dist.is_initialized():
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        world = dist.get_world_size()
    total = count.item()
    return (world / total if total else 0.0), total
