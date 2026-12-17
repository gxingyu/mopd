"""Generate one shard of the paired Qwen3 evaluation, or a short GPU mode probe."""

import argparse
import hashlib
import json
import os
import re

import pyarrow.parquet as pq

from prepare import CLEAN, OUT, ROLES, SETS, STOPS, model_path, render


def samples(source, tok, rank, world):
    _, repeats = SETS[source]
    greedy = source.startswith("if/")
    path = CLEAN / "eval" / (source + ".parquet")
    table = pq.read_table(path, columns=["prompt", "dataset", "sample_id"])
    for i, row in enumerate(table.to_pylist()):
        text = render(tok, row["prompt"])
        for rep in range(repeats):
            if (i * repeats + rep) % world != rank:
                continue
            seed = (
                int(
                    hashlib.sha256(f"42:{source}:{i}:{rep}".encode()).hexdigest()[:8],
                    16,
                )
                % 2147483647
            )
            params = dict(
                temperature=0.0 if greedy else 0.7,
                top_k=-1 if greedy else 20,
                top_p=1.0 if greedy else 0.8,
                seed=seed,
                max_tokens=16384,
                stop_token_ids=STOPS,
            )
            info = dict(
                dataset=row["dataset"],
                idx=i,
                sample_id=str(row["sample_id"]),
                rep=rep,
                prompt_hash=hashlib.sha256(text.encode()).hexdigest(),
                enable_thinking=False,
                **params,
            )
            yield text, params, info


def probe(role):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(42)
    path = model_path(role)
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    source = next(s for s in SETS if s.startswith(role + "/"))
    prompts = pq.read_table(CLEAN / "eval" / (source + ".parquet"), columns=["prompt"])[
        "prompt"
    ][:3]
    texts = [render(tok, p) for p in prompts.to_pylist()]
    inputs = tok(texts, add_special_tokens=False, padding=True, return_tensors="pt").to(
        "cuda"
    )
    model = (
        AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
        .to("cuda")
        .eval()
    )
    assert model.config.rope_theta == 1000000
    with torch.inference_mode():
        ids = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=128,
            eos_token_id=STOPS,
            pad_token_id=tok.pad_token_id,
        )
    replies = tok.batch_decode(
        ids[:, inputs.input_ids.shape[1] :], skip_special_tokens=False
    )
    print(role, source, json.dumps(replies, ensure_ascii=False))
    if any(not s.strip() or re.search(r"</?think>", s, re.I) for s in replies):
        raise ValueError("Inspect mode probe before evaluation")


def generate(role, rank, world, *, model=None, run=None):
    from vllm import LLM, SamplingParams

    assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 1
    engine = LLM(
        model=str(model or model_path(role)),
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.82,
        max_model_len=32768,
        max_num_seqs=128,
        max_num_batched_tokens=8192,
        seed=42,
        enable_prefix_caching=True,
        generation_config="vllm",
    )
    tok = engine.get_tokenizer()
    assert tok.eos_token_id == STOPS[0] and tok.pad_token_id == STOPS[1]
    assert engine.llm_engine.model_config.hf_config.rope_theta == 1000000
    batches = {}
    for source in SETS:
        if role != "student" and not source.startswith(role + "/"):
            continue
        dest = (run or OUT / "stage1") / role / source / f"part0_{rank}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        batches[dest] = list(samples(source, tok, rank, world))
    # Keep long requests together across datasets to avoid a tail per release.
    all_jobs = [job for batch in batches.values() for job in batch]
    print("GENERATING", role, rank, len(all_jobs), flush=True)
    results = engine.generate(
        [t for t, _, _ in all_jobs], [SamplingParams(**p) for _, p, _ in all_jobs]
    )
    assert len(results) == len(all_jobs)
    start = 0
    for dest, jobs in batches.items():
        outputs = results[start : start + len(jobs)]
        start += len(jobs)
        with dest.with_suffix(".tmp").open("w") as f:
            for result, (text, _, info) in zip(outputs, jobs, strict=True):
                ans = result.outputs[0]
                assert (
                    result.prompt == text
                    and ans.token_ids
                    and ans.finish_reason in ("length", "stop")
                )
                assert len(result.prompt_token_ids) + info["max_tokens"] <= 32768
                assert len(ans.token_ids) <= 16384
                if ans.finish_reason == "stop":
                    assert ans.token_ids[-1] in STOPS
                info.update(
                    completion=ans.text,
                    tokens=len(ans.token_ids),
                    finish=ans.finish_reason,
                    last_token=ans.token_ids[-1],
                    empty_think=bool(re.search(r"<think>\s*</think>", ans.text)),
                    think_tag=bool(re.search(r"</?think>", ans.text)),
                )
                f.write(json.dumps(info, ensure_ascii=False) + "\n")
        dest.with_suffix(".tmp").replace(dest)
        print("SAVED", dest, len(jobs), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    args = parser.parse_args()
    if args.probe:
        probe(args.role)
    else:
        generate(args.role, args.rank, args.world)
