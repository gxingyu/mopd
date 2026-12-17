import argparse
import collections
from pathlib import Path

import pyarrow as pa
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

parser = argparse.ArgumentParser()
sizes = parser.add_mutually_exclusive_group()
sizes.add_argument(
    "--u256", action="store_true", help="Select 4096 prompts for Naive MOPD."
)
sizes.add_argument(
    "--u384",
    action="store_true",
    help="Extend the P1 stream to 48 batches for the 384-update runs.",
)
args = parser.parse_args()
count = 4096 if args.u256 else 768 if args.u384 else 384
target = (
    Path(".cache")
    / ("u256" if args.u256 else "p5" if args.u384 else "p03")
    / "natural.parquet"
)
data = pq.read_table("datasets/Open-MOPD-Data/rl_prompt_mix/train.parquet")
tok = AutoTokenizer.from_pretrained(
    "models/Open-MOPD-SmolLM3-3B-MixSFT", local_files_only=True
)
perm = np.random.default_rng(42).permutation(len(data))
rows = []
for i in perm:
    ids = tok.apply_chat_template(
        data["prompt"][int(i)].as_py(), tokenize=True, add_generation_prompt=True
    )
    if len(ids) <= 1024:
        rows.append(int(i))
    if len(rows) == count:
        break
selected = pa.concat_tables([data.slice(i, 1) for i in rows]).combine_chunks()
print(collections.Counter(selected["domain"].to_pylist()))
print(selected["domain"][:16].to_pylist())
assert len(set(rows)) == count
previous = Path(".cache/p03/natural.parquet")
if args.u256:
    if Path(".cache/p5/natural.parquet").exists():
        assert selected.slice(0, 768).equals(pq.read_table(".cache/p5/natural.parquet"))
    for r in (1, 2, 4, 8, 16, 32):
        print(r, collections.Counter(selected["domain"][: count // r].to_pylist()))
if args.u384 and previous.exists():
    assert selected.slice(0, 384).equals(pq.read_table(previous)), "P1 prefix mismatch"
    print("P1 prefix verified (384 rows)")
target.parent.mkdir(parents=True, exist_ok=True)
with target.open("xb") as f:
    pq.write_table(selected, f)
