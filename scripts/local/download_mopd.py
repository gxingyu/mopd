"""Preview or fetch pinned SmolLM3 Open-MOPD checkpoints and selected data."""

import argparse
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORG = "BytedTsinghua-SIA"
MODELS = {
    "MixSFT": "c9e7bad031667828656ead188d7e8ea162c048a4",
    "RL-Math": "5e901bb626b69d711074d2832c41ce1aa4232da8",
    "RL-Code": "e2ce9beec52381350edcdaefebfd08ea67c21b42",
    "RL-IF": "8948051a805883e2db988cae4522de3c29d1d112",
    "Final": "228a146a5d95f00136057347ac4810e6635061b6",
}
DATA_REV = "9e897efe3257599d4300e2d5ee865a1cc714af87"


def verify(path, entry):
    if not path.is_file() or path.stat().st_size != entry.size:
        raise ValueError(f"Missing file or incorrect size: {path}")
    if entry.lfs:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != entry.lfs.sha256:
            raise ValueError(f"SHA-256 mismatch: {path}")
    else:
        # Git identifies ordinary files by the blob header and contents.
        digest = hashlib.sha1(f"blob {entry.size}\0".encode() + path.read_bytes()).hexdigest()
        if digest != entry.blob_id:
            raise ValueError(f"Git blob mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-final", action="store_true", help="Include the reference student")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true", help="Download and verify selected files")
    mode.add_argument("--check", action="store_true", help="Check local files against Hub metadata")
    mode.add_argument("--probe", action="store_true", help="Fetch only model configs and IFEval into .cache")
    args = parser.parse_args()

    # Use ordinary HTTPS through the local proxy. Keep user overrides.
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    repos = [
        ("model", f"Open-MOPD-SmolLM3-3B-{name}", revision)
        for name, revision in MODELS.items()
        if name != "Final" or args.with_final
    ]
    repos.append(("dataset", "Open-MOPD-Data", DATA_REV))
    total = 0
    for kind, name, revision in repos:
        repo_id = f"{ORG}/{name}"
        info = api.repo_info(repo_id, repo_type=kind, revision=revision, files_metadata=True)
        if info.sha != revision:
            raise ValueError(f"Unexpected revision for {repo_id}: {info.sha}")
        files = {item.rfilename: item for item in info.siblings if item.rfilename != ".gitattributes"}
        if kind == "dataset":
            files = {k: v for k, v in files.items() if k == "README.md" or k.startswith(("rl_prompt_mix/", "eval/"))}
        destination = ROOT / f"{kind}s" / name
        if args.probe:
            key = "config.json" if kind == "model" else "eval/if/ifeval_aligned.parquet"
            files = {key: files[key]}
            destination = ROOT / ".cache/probe" / name
        size = sum(item.size for item in files.values())
        total += size
        print(f"{destination.relative_to(ROOT)} @ {revision[:7]}  {len(files)} files  {size:,} bytes", flush=True)
        if args.download or args.probe:
            snapshot_download(
                repo_id=repo_id, repo_type=kind, revision=revision, local_dir=destination,
                allow_patterns=list(files), max_workers=2,
            )
        if args.download or args.probe or args.check:
            for filename, item in files.items():
                verify(destination / filename, item)

    action = "Verified" if args.download or args.check or args.probe else "Preview only"
    gib = f" ({total / 2**30:.2f} GiB)" if total >= 2**30 else ""
    print(f"{action}: {total:,} bytes{gib}")


if __name__ == "__main__":
    main()
