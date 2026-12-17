"""Balanced, aligned B48 prompt stream and separate truncation stress batch."""
from collections import Counter
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from prepare import CLEAN, RAW, VIEW, OUT, render

DOMAINS = ("math", "code", "if")
# 256 planned R1 batches and a reserve for globally empty batches.
BATCHES = 272


def main():
    folder = VIEW / "b48_mask"
    folder.mkdir()
    data = pq.read_table(CLEAN / "rl_prompt_mix/train.parquet")
    tok = AutoTokenizer.from_pretrained(RAW["student"], local_files_only=True)
    prompts = data["prompt"]
    labels = data["domain"].to_pylist()
    rng = np.random.default_rng(42)
    pools = {d: [] for d in DOMAINS}
    for i in rng.permutation(len(data)).tolist():
        d = labels[i]
        if len(pools[d]) == 16 * BATCHES:
            continue
        ids = tok.encode(render(tok, prompts[i].as_py()), add_special_tokens=False)
        if len(ids) <= 1024:
            pools[d].append(dict(row=i, domain=d, prompt_ids=ids))
        if all(len(p) == 16 * BATCHES for p in pools.values()):
            break
    assert all(len(p) == 16 * BATCHES for p in pools.values())
    rows = []
    for i in range(BATCHES):
        batch = [x for d in DOMAINS for x in pools[d][16*i:16*(i+1)]]
        rng.shuffle(batch)
        rows.extend(batch)
    assert len(set(x["row"] for x in rows)) == len(rows)
    # Enrich a disposable smoke batch with known long IF prompts only.
    long_if = []
    for f in sorted((OUT / "state_s42").glob("responses*.jsonl")):
        for r in map(json.loads, f.open()):
            if r["domain"] == "if" and r["finish"] == "length":
                assert labels[r["row"]] == "if"
                assert tok.encode(render(tok, prompts[r["row"]].as_py()), add_special_tokens=False) == r["prompt_ids"]
                long_if.append({k: r[k] for k in ("row", "domain", "prompt_ids")})
    assert 0 < len(long_if) <= 16
    seen = {x["row"] for x in long_if}
    smoke = pools["math"][:16] + pools["code"][:16] + long_if
    smoke += [x for x in pools["if"] if x["row"] not in seen][:48-len(smoke)]
    rng.shuffle(smoke)
    for name, items in (("train", rows), ("smoke", smoke)):
        for i in range(0, len(items), 48):
            assert Counter(x["domain"] for x in items[i:i+48]) == dict.fromkeys(DOMAINS, 16)
        selected = pa.concat_tables([data.slice(x["row"], 1) for x in items]).combine_chunks()
        path = folder / (name + ".parquet")
        pq.write_table(selected, path, compression="zstd")
        assert pq.read_table(path).equals(selected)
        path.with_suffix(".json").write_text(json.dumps(items))
        print(path, len(items), max(len(x["prompt_ids"]) for x in items))


if __name__ == "__main__":
    main()
