"""CPU-only training diagnostics for the fixed 384-update run, with per-step CSVs."""

from collections import Counter
import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from equal_updates import DATA, DEPTHS, TRAIN, audit, check_config
from p5_hits import DOMAINS, infer, possible_chunks

OUT = TRAIN / "code4"


def main():
    assert (
        hashlib.sha256(DATA.read_bytes()).hexdigest()
        == "70818bb8e432f83b00b9a2cff30b831b63f4c1a323b53215c78218864c9d7605"
    )
    table = pq.read_table(DATA, columns=["prompt", "domain"])
    prompts = table["prompt"].to_pylist()
    labels = table["domain"].to_pylist()
    tok = AutoTokenizer.from_pretrained(
        "models/Open-MOPD-SmolLM3-3B-MixSFT", local_files_only=True
    )
    ids = [
        tok.apply_chat_template(p, tokenize=True, add_generation_prompt=True)
        for p in prompts
    ]
    lengths = list(map(len, ids))
    assert len(set(map(tuple, ids))) == len(prompts) == 768
    rows, phases, diagnostics, steps = [], [], [], []
    cfg = None
    for e in DEPTHS:
        path = TRAIN / f"p5ep{e}"
        current = check_config(path, e)
        assert cfg is None or cfg == current
        cfg = current
        stats = audit(path, e, labels, True)
        for record in map(
            json.loads, (path / "metrics.jsonl").read_text().splitlines()
        ):
            i, m = record["step"] - 1, record["data"]
            block = slice(i * 16, (i + 1) * 16)
            domains = [DOMAINS.index(label) for label in labels[block]]
            num_hits = round(m["response_length/clip_ratio"] * 16)
            assert m["response/aborted_ratio"] == 0
            assert next(possible_chunks(m, num_hits), None) is not None
            possible, method = infer(m, domains, lengths[block])
            assert len(possible) == 1, (e, i + 1, possible)
            hits = possible[0]
            assert sum(hits) == num_hits
            phase = 1 + (3 * i) // stats["steps"]
            fields = dict(depth=e, step=i + 1, phase=phase, updates=(i + 1) * 2 * e)
            steps.append(
                dict(
                    **fields,
                    entropy=m["actor/entropy"],
                    grad_norm=m["actor/grad_norm"],
                    hits=num_hits,
                    method=method,
                )
            )
            for idx, d in enumerate(DOMAINS):
                n = domains.count(idx)
                if not n:
                    assert hits[idx] == 0
                    continue
                tokens = m[f"stale_diag/{d}/epoch_0/valid_tokens"]
                rows.append(
                    dict(
                        **fields,
                        domain=d,
                        count=n,
                        tokens=tokens,
                        hits=hits[idx],
                        mean_length=tokens / n,
                        cap_rate=hits[idx] / n,
                    )
                )
                for epoch in range(e):
                    prefix = f"stale_diag/{d}/epoch_{epoch}/"
                    diagnostics.append(
                        dict(
                            **fields,
                            domain=d,
                            epoch=epoch,
                            valid_tokens=tokens,
                            **{
                                key: m[prefix + key]
                                for key in (
                                    "ppo_kl",
                                    "clipfrac",
                                    "topk_clipfrac",
                                    "ratio_p95",
                                )
                            },
                        )
                    )
        for phase in range(4):
            # 0 denotes the full run. Each third contains 128 updates.
            part = pd.DataFrame(
                [
                    r
                    for r in steps
                    if r["depth"] == e and (not phase or r["phase"] == phase)
                ]
            )
            row = dict(
                depth=e,
                phase=phase,
                first=int(part.step.min()),
                last=int(part.step.max()),
                entropy=part.entropy.mean(),
                grad_norm=part.grad_norm.mean(),
                cap_rate=part.hits.sum() / (16 * len(part)),
            )
            for d in DOMAINS:
                samples = [
                    r
                    for r in rows
                    if r["depth"] == e
                    and r["domain"] == d
                    and (not phase or r["phase"] == phase)
                ]
                n = sum(r["count"] for r in samples)
                hits = sum(r["hits"] for r in samples)
                row.update(
                    {
                        d + "_n": n,
                        d + "_mean": sum(r["tokens"] for r in samples) / n,
                        d + "_hits": hits,
                        d + "_cap": hits / n,
                    }
                )
            phases.append(row)
    print(Counter(r["method"] for r in steps))
    for name, data in [
        ("train_steps", steps),
        ("train_domains", rows),
        ("train_phases", phases),
        ("drift_steps", diagnostics),
    ]:
        pd.DataFrame(data).to_csv(OUT / f"{name}.csv", index=False)
    drift = pd.DataFrame(diagnostics)
    result = []
    for (depth, epoch, d), group in drift.groupby(["depth", "epoch", "domain"]):
        result.append(
            dict(
                depth=depth,
                epoch=epoch,
                domain=d,
                steps=len(group),
                tokens=group.valid_tokens.sum(),
                **{
                    key: np.average(group[key], weights=group.valid_tokens)
                    for key in ("ppo_kl", "clipfrac", "topk_clipfrac", "ratio_p95")
                },
            )
        )
    pd.DataFrame(result).to_csv(OUT / "drift_epochs.csv", index=False)
    print(pd.DataFrame(phases).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
