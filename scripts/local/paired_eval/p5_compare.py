"""CPU-only paired P5 statistics. Empirical pass@k uses exactly k fresh trials per question."""

import argparse
import json

import numpy as np
import pandas as pd

from compare import KEY
from p5_features import DEPTHS, EVAL, QUESTION, REPS, ROOT, SIZES

BUCKETS = ["short", "medium", "long", "cap"]
PAIRS = [(8, 4), (16, 4), (32, 8), (16, 8), (32, 16), (32, 4)]


def load_features(domain):
    data = {}
    for depth in DEPTHS:
        with (ROOT / f"p5ep{depth}.{domain}.jsonl").open() as f:
            df = pd.DataFrame(map(json.loads, f)).sort_values(KEY, ignore_index=True)
        assert not df.duplicated(["dataset", "idx", "rep"]).any()
        assert df.groupby(QUESTION).size().eq(REPS[domain]).all()
        assert df.groupby("dataset").idx.nunique().to_dict() == SIZES[domain]
        if data:
            pd.testing.assert_frame_equal(data[4][KEY], df[KEY])
        df["long_stop"] = (df.tokens > 4096) & ~df.truncated
        df["long_win"] = df.long_stop & df.score.eq(1)
        df["short_win"] = df.bucket.eq("short") & df.score.eq(1)
        df["no_code"] = df.status.eq("no_code") if domain == "code" else False
        df["no_code_stop"] = df.no_code & ~df.truncated
        data[depth] = df
    return data


def per_question(df, domain):
    g = df.groupby(QUESTION)
    q = g.agg(
        mean=("score", "mean"),
        passed=("score", "max"),
        tokens=("tokens", "mean"),
        long_share=("long_stop", "mean"),
        long_win=("long_win", "mean"),
        short_win=("short_win", "mean"),
        truncated=("truncated", "mean"),
        repeat=("repeat", "mean"),
        dense=("dense", "mean"),
        empty_think=("empty_think", "mean"),
        unclosed=("unclosed", "mean"),
    )
    q["gap"] = q.passed - q["mean"]
    q["length_sd"] = g.tokens.std(ddof=0)
    if domain == "math":
        q["distinct"] = g.final_int.nunique()
        q["distinct_in_range"] = (
            df[df.final_int.between(0, 999)]
            .groupby(QUESTION)
            .final_int.nunique()
            .reindex(q.index, fill_value=0)
        )
        q["valid"] = g.final_int.count()
        # Distinguish fewer valid responses from less variety among valid ones.
        pairs = g.final_int.value_counts()
        same = (pairs * (pairs - 1)).groupby(level=QUESTION).sum()
        q["same_pairs"] = same.reindex(q.index, fill_value=0)
        q["valid_pairs"] = q.valid * (q.valid - 1)
    if domain == "code":
        q["no_code"] = g.no_code.mean()
        q["no_code_stop"] = g.no_code_stop.mean()
    return q


def resamples(labels, draws=20000):
    """One matrix of question multiplicities, shared across depths and metrics."""
    rng = np.random.default_rng(42)
    weights = np.zeros((draws, len(labels)))
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        sampled = rng.choice(indices, size=(draws, len(indices)))
        np.add.at(weights, (np.arange(draws)[:, None], sampled), 1)
    assert (weights.sum(axis=1) == len(labels)).all()
    return weights


def intervals(questions, domain):
    ref = questions[4].index
    weights = resamples(ref.get_level_values("dataset").to_numpy())
    results = {}
    for e, q in questions.items():
        assert q.index.equals(ref)
        estimates = pd.DataFrame(
            np.vstack([q.mean().values, weights @ q.to_numpy() / len(q)]),
            columns=q.columns,
        )
        if domain != "if":
            estimates["long_accuracy"] = estimates.long_win / estimates.long_share
        if domain == "math":
            estimates["pair_diversity"] = (
                1 - estimates.same_pairs / estimates.valid_pairs
            )
        results[e] = estimates
    rows = []
    for e, base in [(e, None) for e in DEPTHS] + PAIRS:
        values = results[e] if base is None else results[e] - results[base]
        for metric, vec in values.items():
            assert np.isfinite(vec).all()
            lo, hi = np.percentile(vec.iloc[1:], [2.5, 97.5])
            rows.append(
                dict(
                    depth=e,
                    base=base or 0,
                    metric=metric,
                    estimate=vec.iat[0],
                    low=lo,
                    high=hi,
                )
            )
    return rows


def describe(df, q, depth, domain):
    row = dict(
        depth=depth,
        samples=len(df),
        questions=len(q),
        correct=df.score.sum(),
        passed_n=q.passed.sum(),
        all_correct=q["mean"].eq(1).sum(),
        partial=q["mean"].between(0, 1, inclusive="neither").sum(),
        all_wrong=q.passed.eq(0).sum(),
        **q.mean().to_dict(),
    )
    for col in ["tokens", "thought", "body"]:
        for label, value in zip(
            ["mean", "median", "p90"],
            [df[col].mean(), df[col].median(), df[col].quantile(0.9)],
        ):
            row[f"{col}_{label}"] = value
    for col in [
        "truncated",
        "unclosed",
        "missing_open",
        "repeat",
        "repeat_strict",
        "dense",
        "empty_think",
        "long_stop",
        "long_win",
    ]:
        row[f"{col}_n"] = df[col].sum()
    row["repeat_stop_n"] = (df.repeat & ~df.truncated).sum()
    row["long_accuracy"] = df.loc[df.long_stop, "score"].mean()
    if domain == "math":
        row["pair_diversity"] = 1 - q.same_pairs.sum() / q.valid_pairs.sum()
        row["no_answer_n"] = q.valid.eq(0).sum()
    if domain == "code":
        row["no_code_stop_n"] = (df.no_code & ~df.truncated).sum()
    return row


def buckets(data):
    rows = []
    for depth, df in data.items():
        for bucket in BUCKETS:
            block = df[df.bucket == bucket]
            rows.append(
                dict(
                    depth=depth,
                    bucket=bucket,
                    n=len(block),
                    share=len(block) / len(df),
                    correct=block.score.sum(),
                    accuracy=block.score.mean(),
                    contribution=block.score.sum() / len(df),
                )
            )
    return pd.DataFrame(rows)


def decomposition(bins):
    """Symmetric accounting identity, not a causal attribution."""
    indexed = bins.set_index(["depth", "bucket"])
    out = []
    for e, base in PAIRS:
        a, b = indexed.loc[base], indexed.loc[e]
        mix = (b.share - a.share) * (b.accuracy + a.accuracy) / 2
        rate = (b.accuracy - a.accuracy) * (b.share + a.share) / 2
        assert np.allclose(mix + rate, b.contribution - a.contribution)
        for key in BUCKETS:
            out.append(
                dict(
                    depth=e,
                    base=base,
                    bucket=key,
                    mix=mix[key],
                    rate=rate[key],
                    total=mix[key] + rate[key],
                )
            )
    return pd.DataFrame(out)


def failure_kind(row):
    """Precedence for overlapping symptoms. Short, parseable stops are proxies."""
    if row["dense"]:
        return 3
    if row["truncated"]:
        return 2
    if row["status"] == "no_code":
        return 4
    return 1 if row["tokens"] <= 4096 else 5


def losses(data, questions):
    a, b = questions[8], questions[32]
    mask = (a["mean"] > b["mean"]) & (a.long_win > b.long_win)
    cohort = pd.concat([a[mask].add_suffix("_8"), b[mask].add_suffix("_32")], axis=1)
    fields = [
        "score",
        "tokens",
        "thought",
        "body",
        "status",
        "checked",
        "tests",
        "long_win",
        "truncated",
        "repeat",
        "repeat_strict",
        "dense",
        "empty_think",
        "peak_repeat",
        "gram_count",
        "line_count",
        "unclosed",
    ]
    joined = pd.concat(
        [data[8][KEY]] + [data[e][fields].add_suffix(f"_{e}") for e in (8, 32)], axis=1
    )
    joined = joined.join(cohort[["mean_8", "mean_32"]], on=QUESTION, how="inner")
    failed = joined[joined.score_32.eq(0)].copy()
    failed["kind"] = data[32].loc[failed.index].apply(failure_kind, axis=1)
    failed["matched_loss"] = failed.long_win_8
    # A lost long win can coincide with a new short win on the same seed.
    # Such questions qualify even if no individual long win flips to a loss.
    assert failed.groupby(QUESTION).ngroups == len(cohort)
    for e in (8, 32):
        with (EVAL / f"p5ep{e}" / "code_scores.jsonl").open() as f:
            old = pd.DataFrame(map(json.loads, f)).set_index(QUESTION)
        cohort = cohort.join(
            old[["tokens", "score", "status"]].add_suffix(f"_old{e}"), validate="1:1"
        )
    return cohort, failed


def common_long(questions):
    """Question-balanced accuracy where both checkpoints finish at least one long answer."""
    rows = []
    for e, base in PAIRS:
        a, b = questions[base], questions[e]
        keep = a.long_share.gt(0) & b.long_share.gt(0)
        x = (a.loc[keep, "long_win"] / a.loc[keep, "long_share"]).to_numpy()
        y = (b.loc[keep, "long_win"] / b.loc[keep, "long_share"]).to_numpy()
        labels = a.index[keep].get_level_values("dataset").to_numpy()
        weights = resamples(labels)
        lo, hi = np.percentile(weights @ (y - x) / len(labels), [2.5, 97.5])
        rows.append(
            dict(
                depth=e,
                base=base,
                questions=len(labels),
                base_acc=x.mean(),
                depth_acc=y.mean(),
                delta=(y - x).mean(),
                low=lo,
                high=hi,
            )
        )
    return pd.DataFrame(rows)


def analyze(domain):
    data = load_features(domain)
    qs = {e: per_question(df, domain) for e, df in data.items()}
    summary = pd.DataFrame([describe(df, qs[e], e, domain) for e, df in data.items()])
    summary.to_csv(ROOT / f"{domain}_summary.csv", index=False)
    pd.concat(qs, names=["depth"]).to_csv(ROOT / f"{domain}_questions.csv")
    pd.DataFrame(intervals(qs, domain)).to_csv(
        ROOT / f"{domain}_bootstrap.csv", index=False
    )
    if domain != "if":
        common_long(qs).to_csv(ROOT / f"{domain}_common_long.csv", index=False)
        bins = buckets(data)
        bins.to_csv(ROOT / f"{domain}_buckets.csv", index=False)
        decomposition(bins).to_csv(ROOT / f"{domain}_decomposition.csv", index=False)
    if domain == "code":
        cohort, failed = losses(data, qs)
        cohort.to_csv(ROOT / "code_regressions.csv")
        failed.to_csv(ROOT / "code_failures.csv", index=False)
        print("Code regressions", len(cohort), "questions", len(failed), "failures")
        print(pd.crosstab(failed.kind, failed.matched_loss))
        pd.concat(data, names=["depth"]).groupby(
            ["depth", "status", "bucket"]
        ).size().rename("n").to_csv(ROOT / "code_status.csv")
        pd.concat(data, names=["depth"]).groupby(["depth", "empty_think"]).agg(
            samples=("score", "size"),
            correct=("score", "sum"),
            accuracy=("score", "mean"),
            mean_length=("tokens", "mean"),
            no_code_stop=("no_code_stop", "sum"),
            truncated=("truncated", "sum"),
        ).to_csv(ROOT / "code_thinking.csv")
    print(domain, summary.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--domains", nargs="+", choices=list(SIZES), default=list(SIZES)
    )
    for domain in parser.parse_args().domains:
        analyze(domain)
