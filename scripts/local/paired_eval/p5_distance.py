"""CPU audit of the local trusted P5 FSDP checkpoints and their BF16 exports."""

import json
import math
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path("logs/p5/u384")
INIT = Path("models/Open-MOPD-SmolLM3-3B-MixSFT/model.safetensors")


def squared(x):
    return x.square().sum(dtype=torch.float64).item()


def measure(tag, steps):
    ckpt = ROOT / tag / "checkpoints" / f"global_step_{steps}" / "actor"
    merged = Path(".cache/p2") / tag
    mapping = json.loads((merged / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    ranks = [
        torch.load(
            ckpt / f"model_world_size_4_rank_{i}.pt",
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        for i in range(4)
    ]
    sums = []
    count = 0
    with ExitStack() as stack:
        base = stack.enter_context(safe_open(INIT, framework="pt", device="cpu"))
        assert len(mapping) == 327 and set(base.keys()) == set(mapping)
        assert all(rank.keys() == mapping.keys() for rank in ranks)
        files = {
            name: stack.enter_context(
                safe_open(merged / name, framework="pt", device="cpu")
            )
            for name in set(mapping.values())
        }
        for key in base.keys():
            start = base.get_tensor(key)
            end = files[mapping[key]].get_tensor(key)
            assert (
                end.shape == start.shape and end.dtype == start.dtype == torch.bfloat16
            )
            pos = 0
            for rank in ranks:
                shard = rank[key]
                assert len(shard.placements) == 1 and shard.placements[0].is_shard(0)
                assert shard.shape == start.shape and shard.dtype == torch.float32
                for part in shard.to_local().split(1024, dim=0):
                    sl = slice(pos, pos + len(part))
                    rounded = end[sl]
                    assert torch.equal(part.bfloat16(), rounded), (tag, key, pos)
                    origin = start[sl].double()
                    sums.append(
                        (
                            squared(origin),
                            squared(part.double() - origin),
                            squared(rounded.double() - origin),
                        )
                    )
                    count += part.numel()
                    pos += len(part)
            assert pos == len(start)
    norm, raw, bf = [math.sqrt(math.fsum(v)) for v in zip(*sums)]
    assert 0 < raw < math.inf and 0 < bf < math.inf
    return dict(
        parameters=count,
        tensors=len(mapping),
        base_l2=norm,
        fp32_l2=raw,
        fp32_relative=raw / norm,
        bf16_l2=bf,
        bf16_relative=bf / norm,
    )


if __name__ == "__main__":
    out = ROOT / "code4"
    stats = {}
    for tag, row in json.loads((ROOT / "training.json").read_text()).items():
        stats[tag] = measure(tag, row["steps"])
        print(tag, stats[tag], flush=True)
        (out / "distances.json").write_text(json.dumps(stats, indent=2) + "\n")
    assert len({(v["parameters"], v["base_l2"]) for v in stats.values()}) == 1
