#!/usr/bin/env bash
# Generate a separate set of 4 new LCB samples per prompt with the P5 protocol.
set -euo pipefail
source scripts/local/env.sh
if [[ $# -lt 2 || $# -gt 3 || ! "$1" =~ ^p5ep(4|8|16|32)$ || ! "$2" =~ ^[04]$ ]]; then
    echo 'Usage: bash scripts/local/paired_eval/code4.sh p5ep4 0 [--dry-run|--run]' >&2
    exit 2
fi
tag=$1
first=$2
mode=${3:---dry-run}
[[ "$mode" == --dry-run || "$mode" == --run ]] || exit 2
out="$MOPD_ROOT/logs/p5/u384/code4/$tag"
model="$MOPD_ROOT/.cache/p2/$tag"
data="$MOPD_ROOT/datasets/Open-MOPD-Data/eval/code"
test -s "$model/model.safetensors.index.json"
test -s "$model/tokenizer.json"
for v in v5 v6; do test -s "$data/livecodebench_$v.parquet"; done
export CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 RAY_USAGE_STATS_ENABLED=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY RAY_ADDRESS
export no_proxy='*' NO_PROXY='*' NCCL_SOCKET_IFNAME=eth01 GLOO_SOCKET_IFNAME=eth01 NCCL_IB_DISABLE=1
echo "model=$model data=$data out=$out"
echo 'LCB v5 + v6, n=4, T=1.0, top_p=0.95, top_k=20, max_tokens=16384, seed indices 1..4'
if [[ "$mode" == --run ]]; then
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    date +%s >"$out/start"
fi
for ((r=0;r<4;r++)); do
    gpu=$((first+r))
    cmd=(python -u "$MOPD_ROOT/scripts/local/paired_eval/generate.py" "$tag" "$r" 4 --code4)
    printf 'CUDA_VISIBLE_DEVICES=%d ' "$gpu"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if [[ "$mode" == --run ]]; then
        (rc=0; CUDA_VISIBLE_DEVICES=$gpu "${cmd[@]}" >"$out/rank$r.log" 2>&1 || rc=$?; echo "$rc" > "$out/rank$r.status") &
    fi
done
if [[ "$mode" == --dry-run ]]; then exit 0; fi
wait
date +%s >"$out/end"
for ((r=0;r<4;r++)); do
    [[ $(cat "$out/rank$r.status") == 0 && $(wc -l <"$out/part0_$r.jsonl") == 342 ]] || exit 1
done
