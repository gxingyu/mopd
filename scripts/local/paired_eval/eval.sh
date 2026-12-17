#!/bin/bash
set -eu
source scripts/local/env.sh
tag=$1; first=$2; count=$3
flags=()
if [[ "${4:-}" == --u256 ]]; then
    flags+=(--u256)
    export CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH"
fi
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 RAY_USAGE_STATS_ENABLED=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY RAY_ADDRESS
export no_proxy='*' NO_PROXY='*' NCCL_SOCKET_IFNAME=eth01 GLOO_SOCKET_IFNAME=eth01 NCCL_IB_DISABLE=1
out="logs/p2/$tag"; mkdir -p "$out"
if [[ -e "$out/start" ]]; then echo "Use a fresh evaluation tag" >&2; exit 2; fi
date +%s > "$out/start"
for ((r=0;r<count;r++)); do
    (rc=0; CUDA_VISIBLE_DEVICES="$((first+r))" python -u scripts/local/paired_eval/generate.py "$tag" "$r" "$count" "${flags[@]}" >"$out/rank$r.log" 2>&1 || rc=$?; echo "$rc" > "$out/rank$r.status") &
done
wait
date +%s >"$out/end"
for ((r=0;r<count;r++)); do
    [[ $(cat "$out/rank$r.status") == 0 ]] || exit 1
done
