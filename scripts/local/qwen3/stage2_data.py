"""Freeze a common prompt stream with enough rows for a later U512."""

from collections import Counter
import hashlib
import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from prepare import CLEAN, RAW, VIEW, render


def main():
    tok = AutoTokenizer.from_pretrained(RAW["student"], local_files_only=True)
    t = pq.read_table(CLEAN / "rl_prompt_mix/train.parquet")
    ids, manifest = [], []
    for i in np.random.default_rng(42).permutation(len(t)).tolist():
        s = render(tok, t["prompt"][i].as_py())
        tokens = tok.encode(s, add_special_tokens=False)
        if len(tokens) > 1024:
            continue
        ids.append(i)
        manifest.append(dict(row=i, domain=t["domain"][i].as_py(), prompt_ids=tokens))
        if len(ids) == 8192:
            break
    digest = hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()
    assert digest == "8b400c26cf555bd8050969a844ab3d96c25cfb7476f1958eecf4c50b68c3ad75"
    for r in (1, 2, 4, 8, 16, 32):
        print(r, Counter(m["domain"] for m in manifest[: 4096 // r]))
    base = VIEW / "stage2"
    base.mkdir()
    (base / "manifest.json").write_text(json.dumps(manifest))
    selected = pa.concat_tables([t.slice(i, 1) for i in ids]).combine_chunks()
    pq.write_table(selected, base / "train.parquet", compression="zstd")
    assert pq.read_table(base / "train.parquet").equals(selected)
    print(digest, max(len(m["prompt_ids"]) for m in manifest[:16]))


if __name__ == "__main__":
    main()
