"""Freeze disjoint prefixes and sample initial-student trajectories for state analysis."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
import time

import numpy as np
from prepare import CLEAN, OUT, ROLES, SETS, STOPS, VIEW, model_path, render

BASE = OUT / "state_s42"
PARAMS = dict(
    temperature=1.0, top_p=1.0, top_k=-1, max_tokens=8192, stop_token_ids=STOPS
)
DOM = ROLES[1:]


def shingles(text):
    s = "".join(text.casefold().split())
    return {hash(s[i : i + 9]) for i in range(max(1, len(s) - 8))}


def select():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path("student"))
    rows = json.loads((VIEW / "stage2/manifest.json").read_text())
    prompts = pq.read_table(VIEW / "stage2/train.parquet", columns=["prompt"])[
        "prompt"
    ].to_pylist()
    index = defaultdict(list)
    lengths = []

    def add(sh):
        for key in sh:
            index[key].append(len(lengths))
        lengths.append(len(sh))

    for p in prompts[:4096]:
        add(shingles(p[-1]["content"]))
    for name in SETS:
        for p in pq.read_table(
            CLEAN / "eval" / (name + ".parquet"), columns=["prompt"]
        )["prompt"].to_pylist():
            add(shingles(p[-1]["content"]))
    ids = list(range(128))
    counts = Counter()
    rng = np.random.default_rng(42)
    skips = []
    for i in rng.permutation(np.arange(4096, 8192)).tolist():
        dom = rows[i]["domain"]
        if counts[dom] >= 64:
            continue
        sh = shingles(prompts[i][-1]["content"])
        common = Counter(j for key in sh for j in index[key])
        best = max(
            (v / (len(sh) + lengths[j] - v) for j, v in common.items()), default=0
        )
        if best >= 0.8:
            skips.append([i, best])
            continue
        add(sh)
        ids.append(i)
        counts[dom] += 1
        if len(ids) == 320:
            break
    assert len(ids) == 320 and len(set(rows[i]["row"] for i in ids)) == 320
    selected = []
    for j, i in enumerate(ids):
        assert (
            tok.encode(render(tok, prompts[i]), add_special_tokens=False)
            == rows[i]["prompt_ids"]
        )
        selected.append(dict(**rows[i], idx=j, manifest_index=i, seed=42 + j))
    print(counts, "skipped", skips)
    with (BASE / "selection.json").open("x") as f:
        json.dump(selected, f)


def generate(rank):
    from vllm import LLM, SamplingParams

    jobs = json.loads((BASE / "selection.json").read_text())[rank::8]
    assert len(jobs) == 40
    dest = BASE / f"responses{rank}.jsonl"
    assert not dest.exists()
    engine = LLM(
        model=str(model_path("student")),
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.7,
        max_model_len=9216,
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        seed=42,
        enable_prefix_caching=True,
        generation_config="vllm",
    )
    results = engine.generate(
        [dict(prompt_token_ids=x["prompt_ids"]) for x in jobs],
        [SamplingParams(**PARAMS, seed=x["seed"]) for x in jobs],
    )
    with dest.with_suffix(".tmp").open("w") as f:
        for x, y in zip(jobs, results, strict=True):
            a = y.outputs[0]
            ids = list(a.token_ids)
            assert list(y.prompt_token_ids) == x["prompt_ids"] and 0 < len(ids) <= 8192
            assert not set(STOPS).intersection(ids[:-1])
            assert (a.finish_reason == "stop" and ids[-1] in STOPS) or (
                a.finish_reason == "length" and len(ids) == 8192
            )
            digest = sha256(
                np.asarray(x["prompt_ids"] + ids, dtype="<i4").tobytes()
            ).hexdigest()
            print(
                json.dumps(
                    dict(**x, response_ids=ids, finish=a.finish_reason, sha256=digest)
                ),
                file=f,
            )
    dest.with_suffix(".tmp").replace(dest)


def records():
    rows = sorted(
        [
            json.loads(line)
            for r in range(8)
            for line in (BASE / f"responses{r}.jsonl").read_text().splitlines()
        ],
        key=lambda x: x["idx"],
    )
    for i, (x, m) in enumerate(
        zip(rows, json.loads((BASE / "selection.json").read_text()), strict=True)
    ):
        assert x["idx"] == i and all(x[k] == v for k, v in m.items())
        assert (
            sha256(
                np.asarray(x["prompt_ids"] + x["response_ids"], dtype="<i4").tobytes()
            ).hexdigest()
            == x["sha256"]
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["select", "generate"])
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    print(
        time.time(),
        a,
        BASE,
        VIEW / "stage2",
        PARAMS,
        {k: str(model_path(k)) for k in ROLES},
    )
    if not a.dry_run:
        if a.action == "select":
            select()
        else:
            assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 1
            generate(a.rank)
        print("done", time.time())
