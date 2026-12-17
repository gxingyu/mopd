"""Fetch pinned HF files, resume complete byte ranges and verify Git/LFS hashes."""

import argparse
import hashlib
import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[3]
MODELS = json.loads(Path(__file__).with_name("models.json").read_text())
DIR = ROOT / "models/qwen3"
BLOCK = 32 << 20


def check(path, size, digest):
    if path.stat().st_size != size:
        raise ValueError(f"Incorrect size: {path}")
    with path.open("rb") as f:
        if len(digest) == 64:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        else:
            actual = hashlib.sha1(f"blob {size}\0".encode() + f.read()).hexdigest()
    if actual != digest:
        raise ValueError(f"Checksum mismatch: {path}")


def check_index(folder):
    """Compare each shard's tensor headers to the pinned BF16 checkpoint index."""
    from safetensors import safe_open

    index = json.loads((folder / "model.safetensors.index.json").read_text())
    weights = index["weight_map"]
    shards = sorted(folder.glob("*.safetensors"))
    if {p.name for p in shards} != set(weights.values()):
        raise ValueError(f"Unexpected or missing shards: {folder}")
    total = 0
    for path in shards:
        with safe_open(path, framework="np") as f:
            if set(f.keys()) != {k for k, v in weights.items() if v == path.name}:
                raise ValueError(f"Tensor index mismatch: {path}")
            for key in f.keys():
                tensor = f.get_slice(key)
                if tensor.get_dtype() != "BF16":
                    raise ValueError(f"Unexpected dtype: {path} {key}")
                total += 2 * math.prod(tensor.get_shape())
    if total != index["metadata"]["total_size"]:
        raise ValueError(f"Tensor size mismatch: {folder}")
    print(folder.name, len(shards), "shards", len(weights), "BF16 tensors")


def fetch(url, part, start, size):
    end = min(start + BLOCK, size) - 1
    if part.exists() and part.stat().st_size == end - start + 1:
        return
    headers = {"Range": f"bytes={start}-{end}"} if size > BLOCK else {}
    for attempt in range(6):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(15, 90)) as r:
                r.raise_for_status()
                if (
                    headers
                    and r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                ):
                    raise ValueError("Incorrect HTTP Range")
                with part.with_suffix(".tmp").open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                    if f.tell() != end - start + 1:
                        raise ValueError("Incomplete download")
            part.with_suffix(".tmp").replace(part)
            return
        except (requests.RequestException, ValueError) as exc:
            print(part.name, type(exc).__name__, attempt, flush=True)
            if attempt == 5:
                raise RuntimeError(f"Failed: {part}") from None
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for action in ("download", "check", "dry-run"):
        mode.add_argument("--" + action, action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    files = []
    for repo, spec in MODELS.items():
        folder = DIR / repo.split("/")[1]
        print(
            folder,
            spec["revision"],
            sum(n for n, _ in spec["files"].values()),
            flush=True,
        )
        for name, (size, digest) in spec["files"].items():
            url = f"https://huggingface.co/{repo}/resolve/{spec['revision']}/{name}"
            files.append((folder / name, url, size, digest))
    if args.dry_run:
        return
    with ThreadPoolExecutor(args.workers) as pool:
        pending = []
        for path, url, size, digest in sorted(
            files, key=lambda x: x[0].suffix == ".safetensors"
        ):
            if args.check or path.exists():
                check(path, size, digest)
                print("verified", path, flush=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            cache = path.with_name("." + path.name + ".parts")
            cache.mkdir(exist_ok=True)
            parts = [
                (cache / f"{start}.part", start) for start in range(0, size, BLOCK)
            ]
            jobs = [pool.submit(fetch, url, p, start, size) for p, start in parts]
            pending.append((jobs, parts, path, size, digest))
        for jobs, parts, path, size, digest in pending:
            for job in jobs:
                job.result()
            tmp = path.with_suffix(".incomplete")
            with tmp.open("wb") as dest:
                for part, _ in parts:
                    with part.open("rb") as src:
                        shutil.copyfileobj(src, dest, 1 << 20)
            check(tmp, size, digest)
            tmp.replace(path)
            for part, _ in parts:
                part.unlink()
            parts[0][0].parent.rmdir()
            print("verified", path, flush=True)
    for repo in MODELS:
        check_index(DIR / repo.split("/")[1])
    print(f"Verified {len(files)} files, {sum(x[2] for x in files):,} bytes")


if __name__ == "__main__":
    main()
