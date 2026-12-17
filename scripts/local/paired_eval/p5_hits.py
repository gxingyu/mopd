"""Recover per-domain 4096 hits from P5 aggregate logs by eliminating impossible counts.

Requires the synchronous, ordered 16-row batches, right-padded responses, Top-16
overlap diagnostics and four contiguous pre-balancing shards used by P5. No
per-response length or per-question hit flag is imputed. Return every surviving
triple. The caller must not treat a non-singleton as an identified count.
"""

from collections import defaultdict
from itertools import permutations, product

import numpy as np

DOMAINS = ("math", "code", "if")
CAP = 4096
BLOCK = 1024
K = 16
BATCH = 16


def possible_chunks(metrics, hits):
    """Enumerate integer (valid positions, overlaps) consistent with FP32 logs.

    The trainer divides the integer overlap count by K * valid positions,
    per chunk and overall. Even at the largest denominator the FP32 rounding
    interval corresponds to <1 numerator count. Test the rounded integer for
    every denominator, then match both sums across the four chunks.
    """
    total = int(BATCH * metrics["response_length/mean"])
    num = round(metrics["val-topk/overlap_ratio"] * total * K)
    assert np.float32(num / (total * K)) == metrics["val-topk/overlap_ratio"]
    pairs = []
    for start in range(0, CAP, BLOCK):
        key = f"val-topk/overlap_ratio_chunk_{start}_{start + BLOCK}"
        if key not in metrics:
            pairs.append([(0, 0)])
            continue
        ratio = metrics[key]
        lengths = np.arange(max(1, hits * BLOCK), BATCH * BLOCK + 1)
        overlap = np.rint(lengths * K * ratio).astype(int)
        keep = (overlap / (lengths * K)).astype(np.float32) == ratio
        pairs.append(
            list(zip(lengths[keep].tolist(), overlap[keep].tolist(), strict=True))
        )
    first = defaultdict(list)
    for (a, w), (b, x) in product(*pairs[:2]):
        if a >= b:
            first[a + b, w + x].append((a, b))
    for (c, y), (d, z) in product(*pairs[2:]):
        if c >= d:
            for a, b in first.get((total - c - d, num - y - z), []):
                if b >= c:
                    yield a, b, c, d


def histograms(chunks, minimum, hits):
    """Possible counts and token sums in each output-length bin, excluding hits."""

    def visit(j, longer):
        extra = chunks[j] - BLOCK * longer
        low, high = max(minimum, BLOCK * j + 1), min(CAP - 1, BLOCK * (j + 1))
        for n in range(BATCH - longer + 1):
            if not n * (low - BLOCK * j) <= extra <= n * (high - BLOCK * j):
                continue
            current = (n, extra + BLOCK * j * n, low, high)
            if j:
                for rest in visit(j - 1, longer + n):
                    yield rest + [current]
            elif n + longer == BATCH:
                yield [current]

    yield from visit(3, hits)


def allocations(hist, counts, totals, hits):
    """Necessary integer bounds for each domain-by-length cell."""

    def rows(n, target):
        for row in product(*(range(min(n, q) + 1) for q, _, _, _ in hist)):
            if sum(row) != n:
                continue
            # Both this row and the other two must fit in each bin.
            lower = [
                max(v * lower_bound, t - (q - v) * upper_bound)
                for v, (q, t, lower_bound, upper_bound) in zip(row, hist, strict=True)
            ]
            upper = [
                min(v * upper_bound, t - (q - v) * lower_bound)
                for v, (q, t, lower_bound, upper_bound) in zip(row, hist, strict=True)
            ]
            if all(a <= b for a, b in zip(lower, upper, strict=True)) and sum(
                lower
            ) <= target <= sum(upper):
                yield row

    choices = [
        rows(n - h, t - CAP * h) for n, t, h in zip(counts, totals, hits, strict=True)
    ]
    for alloc in product(*choices):
        if [sum(col) for col in zip(*alloc, strict=True)] == [r[0] for r in hist]:
            yield alloc


def workload(length):
    # verl.utils.seqlen_balancing.calculate_workload, before Karmarkar-Karp balancing.
    return (24576 + length) * length


def matching_quartets(bounds, prompts, goal):
    """All ways four prompt + reply lengths can yield the logged max workload."""
    values = [
        np.arange(lower_bound + p, h + p + 1)
        for (lower_bound, h), p in zip(bounds, prompts, strict=True)
    ]
    if (
        not sum(workload(v[0]) for v in values)
        <= goal
        <= sum(workload(v[-1]) for v in values)
    ):
        return
    a, b, c, d = map(workload, values)
    left = (a[:, None] + b).ravel()
    right = (goal - c[:, None] - d).ravel()
    # Preserve all colliding pair sums, including permutations.
    order = np.argsort(left)
    sorted_left = left[order]
    lo = np.searchsorted(sorted_left, right)
    hi = np.searchsorted(sorted_left, right, side="right")
    for j in np.flatnonzero(lo < hi):
        for i in order[lo[j] : hi[j]]:
            offsets = (*divmod(int(i), len(b)), *divmod(int(j), len(d)))
            yield [
                k + lower_bound
                for k, (lower_bound, _) in zip(offsets, bounds, strict=True)
            ]


def admits_max(hist, alloc, totals, hits, domains, prompts, goal):
    # Include cap hits as their own singleton-length bin.
    hist = hist + [(sum(hits), CAP * sum(hits), CAP, CAP)]
    cells = [list(row) + [h] for row, h in zip(alloc, hits, strict=True)]

    def remaining(rem, row_sums, col_sums):
        # Remove the four observed lengths, then apply both margins again.
        for row, target in zip(rem, row_sums, strict=True):
            low_sum = high_sum = 0
            for n, col, t, (_, _, lower_bound, upper_bound) in zip(
                row, zip(*rem, strict=True), col_sums, hist, strict=True
            ):
                other = sum(col) - n
                low_sum += max(n * lower_bound, t - other * upper_bound)
                high_sum += min(n * upper_bound, t - other * lower_bound)
            if not low_sum <= target <= high_sum:
                return False
        return True

    def interval(d, j):
        row = cells[d]
        n, t, lower_bound, upper_bound = hist[j]
        lower = max(
            lower_bound,
            t - (n - 1) * upper_bound,
            totals[d]
            - sum(v * b[3] for v, b in zip(row, hist, strict=True))
            + upper_bound,
        )
        upper = min(
            upper_bound,
            t - (n - 1) * lower_bound,
            totals[d]
            - sum(v * b[2] for v, b in zip(row, hist, strict=True))
            + lower_bound,
        )
        return lower, upper

    bins = [[j for j, n in enumerate(row) for _ in range(n)] for row in cells]
    for start in range(0, BATCH, 4):
        group = domains[start : start + 4]
        choices = [set(permutations(row, group.count(d))) for d, row in enumerate(bins)]
        for selected in product(*choices):
            indices = [iter(row) for row in selected]
            positions = [(d, next(indices[d])) for d in group]
            bounds = [interval(d, j) for d, j in positions]
            if any(lower_bound > upper_bound for lower_bound, upper_bound in bounds):
                continue
            for lengths in matching_quartets(bounds, prompts[start : start + 4], goal):
                rem = [row.copy() for row in cells]
                row_sums = list(totals)
                col_sums = [b[1] for b in hist]
                for (d, j), v in zip(positions, lengths, strict=True):
                    rem[d][j] -= 1
                    row_sums[d] -= v
                    col_sums[j] -= v
                if remaining(rem, row_sums, col_sums):
                    return True
    return False


def infer(metrics, domains, prompts):
    minimum = int(metrics["response_length/min"])
    hits = int(metrics["response_length/clip_ratio"] * BATCH)
    counts = [domains.count(d) for d in range(3)]
    totals = [int(metrics[f"stale_diag/{d}/epoch_0/valid_tokens"]) for d in DOMAINS]
    assert len(prompts) == sum(counts) == BATCH and minimum > 0
    assert sum(totals) == BATCH * metrics["response_length/mean"]
    assert sum(prompts) == BATCH * metrics["prompt_length/mean"]
    assert (
        min(prompts) == metrics["prompt_length/min"]
        and max(prompts) == metrics["prompt_length/max"]
    )
    choices = [
        [
            h
            for h in range(n + 1)
            if (n - h) * minimum <= t - CAP * h <= (n - h) * (CAP - 1)
        ]
        for n, t in zip(counts, totals, strict=True)
    ]
    possible = [h for h in product(*choices) if sum(h) == hits]
    if len(possible) <= 1:
        return possible, "domain_totals"
    profiles = [
        (h, hist, alloc)
        for chunks in possible_chunks(metrics, hits)
        for hist in histograms(chunks, minimum, hits)
        for h in possible
        for alloc in allocations(hist, counts, totals, h)
    ]
    possible = sorted({entry[0] for entry in profiles})
    if len(possible) <= 1:
        return possible, "chunk_overlap"
    goal = int(metrics["global_seqlen/max"])
    return sorted(
        {
            h
            for h, hist, alloc in profiles
            if admits_max(hist, alloc, totals, h, domains, prompts, goal)
        }
    ), "prebalance_max"
