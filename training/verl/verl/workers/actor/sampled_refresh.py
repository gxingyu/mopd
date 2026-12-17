"""Refresh the sampled-token direct reward, keeping the rollout denominator fixed."""

import torch


@torch.no_grad()
def refresh_sampled(fixed, old, current, mask):
    if fixed.ndim != 2 or not (fixed.shape == old.shape == current.shape == mask.shape):
        raise ValueError("Expected aligned 2D fixed advantages, old/current logp and mask")
    # A0 = teacher - old. Always start from A0, never from the previous epoch.
    return (fixed.float() - (current.float() - old.float())).masked_fill(~mask.bool(), 0)


FIELDS = (
    "fixed_mean",
    "refresh_mean",
    "signed_change",
    "abs_change",
    "pos_to_neg",
    "neg_to_pos",
    "flip",
    "gradient_flip",
    "gradient_on",
    "gradient_off",
    "fixed_clip",
    "refresh_clip",
    "fixed_dual",
    "refresh_dual",
    "abs_fixed",
    "abs_fixed_flipped",
)


@torch.no_grad()
def refresh_stats(fixed, refreshed, old, current, mask, config):
    """Per-response sums for exact token pooling over DP ranks. No extra forwards."""
    lo = config.clip_ratio if config.clip_ratio_low is None else config.clip_ratio_low
    hi = config.clip_ratio if config.clip_ratio_high is None else config.clip_ratio_high
    delta = current - old
    ratio = delta.clamp(-20, 20).exp()
    clipped = ratio.clamp(1 - lo, 1 + hi)

    def indicators(adv):
        # Match compute_policy_loss_vanilla. At a dual-clip tie torch.minimum
        # splits the gradient, leaving its sign unchanged.
        raw, bounded = -adv * ratio, -adv * clipped
        clip = bounded > raw
        dual = (adv < 0) & (torch.maximum(raw, bounded) > -adv * config.get("clip_ratio_c", 3.0))
        active = (adv != 0) & ~clip & ~dual & (delta.abs() <= 20)
        return clip, dual, active

    fc, fd, fa = indicators(fixed)
    rc, rd, ra = indicators(refreshed)
    pn = (fixed > 0) & (refreshed < 0)
    np_ = (fixed < 0) & (refreshed > 0)
    flip = pn | np_
    diff = refreshed - fixed.float()
    parts = (
        fixed,
        refreshed,
        diff,
        diff.abs(),
        pn,
        np_,
        flip,
        flip & fa & ra,
        ra & ~fa,
        fa & ~ra,
        fc,
        rc,
        fd,
        rd,
        fixed.abs(),
        fixed.abs() * flip,
    )
    valid = mask.bool()
    return torch.stack([v.float().masked_fill(~valid, 0).sum(-1) for v in parts], dim=1)
