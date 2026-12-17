"""Single-device generation. Use the same per-sample seeds and data order on every checkpoint."""

import hashlib
import json
from pathlib import Path
import sys
import time

import pyarrow.parquet as pq


def main():
    from evals.rollout_engine.vllm_rollout import prompt_to_text
    from vllm import LLM, SamplingParams

    tag, rank, world = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if sys.argv[4:] not in ([], ["--code4"], ["--u256"], ["--ifbench"]):
        raise ValueError("Expected TAG RANK WORLD [--code4|--u256|--ifbench]")
    code4 = sys.argv[4:] == ["--code4"]
    u256 = sys.argv[4:] == ["--u256"]
    out = Path("logs/p5/u384/code4" if code4 else "logs/p2") / tag
    ifbench = sys.argv[4:] == ["--ifbench"]
    if ifbench:
        out = Path("logs/u256/ifbench") / tag
    data = Path("datasets/Open-MOPD-Data/eval")
    model = str(Path(".cache/p2", tag).resolve())
    engine = LLM(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.82,
        max_model_len=32768,
        max_num_seqs=128,
        max_num_batched_tokens=8192,
        seed=42,
        enable_prefix_caching=True,
        generation_config="vllm",
        disable_log_stats=False,
    )
    tok = engine.get_tokenizer()
    assert tok.eos_token_id == 128012
    groups = [
        [("if/ifeval_aligned", 1, 1.0, 8192)],
        [
            ("code/livecodebench_v5", 1, 1.0, 16384),
            ("code/livecodebench_v6", 1, 1.0, 16384),
            ("math/aime24", 8, 0.6, 16384),
            ("math/aime25", 8, 0.6, 16384),
        ],
    ]
    if ifbench:
        groups = [[("if/ifbench_test_aligned", 1, 1.0, 16384)]]
    if code4:
        groups = [[(src, 4, t, cap) for src, _, t, cap in groups[1] if src.startswith("code/")]]
    if u256:
        groups = [
            [(src, 4 if src.startswith("code/") else n, t, 16384) for src, n, t, _ in group]
            for group in groups
        ]
    for group_num, group in enumerate(groups):
        target = out / f"part{group_num}_{rank}.jsonl"
        if target.exists():
            continue
        jobs = []
        for source, repeats, t, maxlen in group:
            table = pq.read_table(
                data / (source + ".parquet"), columns=["prompt", "dataset", "sample_id"]
            )
            for idx, row in enumerate(table.to_pylist()):
                text = prompt_to_text(row["prompt"], tok, True)
                for rep in range(repeats):
                    if (idx * repeats + rep) % world != rank:
                        continue
                    seed = (
                        int(
                            hashlib.sha256(
                                # The original Code answer used seed index zero.
                                f"42:{source}:{idx}:{rep + int(code4)}".encode()
                            ).hexdigest()[:8],
                            16,
                        )
                        % 2147483647
                    )
                    params = SamplingParams(
                        temperature=t,
                        top_k=20,
                        top_p=0.95,
                        seed=seed,
                        max_tokens=maxlen,
                        stop_token_ids=[128012],
                    )
                    info = dict(
                        dataset=row["dataset"],
                        idx=idx,
                        sample_id=str(row["sample_id"]),
                        rep=rep,
                        seed=seed,
                        prompt_hash=hashlib.sha256(text.encode()).hexdigest(),
                        temperature=t,
                        max_tokens=maxlen,
                    )
                    jobs.append((text, params, info))
        start = time.time()
        print("GENERATING", rank, len(jobs), flush=True)
        res = engine.generate([j[0] for j in jobs], [j[1] for j in jobs], use_tqdm=True)
        with target.with_suffix(".tmp").open("w") as fp:
            for result, (_, _, info) in zip(res, jobs, strict=True):
                ans = result.outputs[0]
                ids = list(ans.token_ids)
                assert len(ids) > 0 and ans.finish_reason in ("length", "stop")
                think = ans.text.split("</think>", 1)
                info.update(
                    completion=ans.text,
                    tokens=len(ids),
                    finish=ans.finish_reason,
                    think_tokens=len(
                        tok.encode(
                            think[0].split("<think>")[-1], add_special_tokens=False
                        )
                    )
                    if len(think) > 1
                    else None,
                )
                fp.write(json.dumps(info, ensure_ascii=False) + "\n")
        target.with_suffix(".tmp").replace(target)
        print("SAVED", target, time.time() - start, flush=True)


if __name__ == "__main__":
    main()
