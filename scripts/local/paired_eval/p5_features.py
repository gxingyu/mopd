"""Join saved answers with their original verdicts. Never run generated code here."""

import argparse
from array import array
from collections import Counter
import json
import re

from tokenizers import Tokenizer

from compare import KEY
from equal_updates import DEPTHS, EVAL, TRAIN
from score import final_answer
from evals.verifier.score_functions.math.aime import extract_aime_final_answer

ROOT = TRAIN / "code4"
SIZES = {
    "if": {"ifeval": 541},
    "math": {"aime24": 30, "aime25": 30},
    "code": {"livecodebench_v5": 167, "livecodebench_v6": 175},
}
REPS = {"code": 4, "if": 1, "math": 8}
QUESTION = ["dataset", "idx", "sample_id"]


def segments(text):
    left, closed, right = text.partition("</think>")
    _, opened, thinking = left.partition("<think>")
    if not opened and not closed:
        return "", text, False, True
    return thinking if opened else left, right, bool(opened and not closed), not opened


def repeated(text, ids):
    """Separate widely scattered repetition from dense runs of repeated 12-grams."""
    lines = Counter(
        " ".join(s.split()) for s in text.splitlines() if len("".join(s.split())) >= 60
    )
    tokens = array("I", ids)
    raw = tokens.tobytes()
    width = tokens.itemsize
    grams = {}
    # Window of 512 starts. A hit has a matching start within the previous 512.
    recent = bytearray(512)
    count = peak = 0
    for i in range(len(tokens) - 11):
        g = raw[i * width : (i + 12) * width]
        prev, last, n = grams.get(g, (-513, -12, 0))
        hit = i - prev <= 512
        count += hit - recent[i % 512]
        recent[i % 512] = hit
        if i >= 511:
            peak = max(peak, count)
        if i >= last + 12:
            last, n = i, n + 1
        grams[g] = (i, last, n)
    line = max(lines.values(), default=0)
    gram = max((n for _, _, n in grams.values()), default=0)
    return dict(
        line_count=line,
        gram_count=gram,
        repeat=line >= 5 or gram >= 16,
        repeat_strict=line >= 8 or gram >= 32,
        peak_repeat=peak,
        dense=peak >= 384,
    )


def bucket(finish, tokens):
    if finish == "length":
        return "cap"
    if tokens <= 4096:
        return "short"
    return "medium" if tokens <= 8192 else "long"


def answer_value(text):
    value = extract_aime_final_answer(final_answer(text))
    if re.fullmatch(r"-?\d+", value) and len(value) < 4300:
        return int(value)
    return None


def rows(tag, domain):
    source = ROOT / tag if domain == "code" else EVAL / tag
    sizes = SIZES[domain]
    reps = REPS[domain]
    with (source / f"{domain}_scores.jsonl").open() as f:
        scores = {}
        for r in map(json.loads, f):
            key = (r["dataset"], r["idx"], r["rep"])
            assert key not in scores
            scores[key] = r
    assert set(scores) == {
        (name, i, j) for name, n in sizes.items() for i in range(n) for j in range(reps)
    }
    part = 1 if domain == "math" else 0
    for rank in range(4):
        with (source / f"part{part}_{rank}.jsonl").open() as f:
            for raw in map(json.loads, f):
                if raw["dataset"] not in sizes:
                    assert domain == "math" and raw["dataset"].startswith(
                        "livecodebench"
                    )
                    continue
                score = scores.pop((raw["dataset"], raw["idx"], raw["rep"]))
                assert all(
                    score[k] == raw[k]
                    for k in KEY + ["tokens", "finish", "think_tokens"]
                )
                assert (
                    score["score"] in (0, 1)
                    and 0 < score["tokens"] <= score["max_tokens"]
                )
                assert raw["finish"] in ("stop", "length")
                if raw["finish"] == "length":
                    assert raw["tokens"] == raw["max_tokens"]
                yield score, raw["completion"]
    assert not scores


def features(record, text, tok, domain):
    thought, body, unclosed, missing = segments(text)
    ids = tok.encode(text, add_special_tokens=False).ids
    think = len(tok.encode(thought, add_special_tokens=False).ids)
    answer = len(tok.encode(body, add_special_tokens=False).ids)
    if record["think_tokens"] is not None and text.count("<think>") == 1:
        assert think == record["think_tokens"]
    return dict(
        **record,
        thought=think,
        empty_think=not thought.strip() and not missing and not unclosed,
        body=answer,
        unclosed=unclosed,
        missing_open=missing,
        truncated=record["finish"] == "length",
        bucket=bucket(record["finish"], record["tokens"]),
        final_int=answer_value(text) if domain == "math" else None,
        **repeated(text, ids),
    )


def build(tag, domain, tok):
    target = ROOT / f"{tag}.{domain}.jsonl"
    with target.with_suffix(".tmp").open("w") as f:
        for score, text in rows(tag, domain):
            value = features(score, text, tok, domain)
            f.write(json.dumps(value) + "\n")
    target.with_suffix(".tmp").replace(target)
    print("Saved", target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--depths", nargs="+", type=int, choices=DEPTHS, default=DEPTHS)
    parser.add_argument(
        "--domains", nargs="+", choices=list(SIZES), default=list(SIZES)
    )
    args = parser.parse_args()
    tok = Tokenizer.from_file("models/Open-MOPD-SmolLM3-3B-MixSFT/tokenizer.json")
    for depth in args.depths:
        for domain in args.domains:
            build(f"p5ep{depth}", domain, tok)
