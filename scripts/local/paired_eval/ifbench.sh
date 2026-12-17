#!/usr/bin/env bash
# Run from the repository root, one GPU per existing U256 model.
set -euo pipefail
source scripts/local/env.sh
tag=${1:?Expected U256 tag}
gpu=${2:?Expected GPU index}
mode=${3:---dry-run}
[[ $tag =~ ^u256(mixsft|r(1|2|4|8|16|32))$ && $gpu =~ ^[0-9]+$ ]]
[[ $mode == --dry-run || $mode == --run ]]
model=$(realpath "$MOPD_ROOT/.cache/p2/$tag")
data="$MOPD_ROOT/datasets/Open-MOPD-Data/eval/if/ifbench_test_aligned.parquet"
out="$MOPD_ROOT/logs/u256/ifbench/$tag"
test -s "$data"
test -s "$model/config.json"
for f in "$model"/model*.safetensors; do test -s "$f"; done
for f in tokenizer.json chat_template.jinja; do
    cmp "$model/$f" "$MOPD_ROOT/models/Open-MOPD-SmolLM3-3B-MixSFT/$f"
done
cmd=(python -u "$MOPD_ROOT/scripts/local/paired_eval/generate.py" "$tag" 0 1 --ifbench)
echo "model=$model data=$data out=$out teachers=none"
printf 'CUDA_VISIBLE_DEVICES=%s ' "$gpu"
printf '%q ' "${cmd[@]}"
printf '\n'
if [[ $mode == --dry-run ]]; then exit 0; fi
mkdir -p "$(dirname "$out")"
mkdir "$out"
trap 'echo "$?" > "$out/status"' EXIT
export CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH" CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY RAY_ADDRESS
echo "$gpu" > "$out/gpu"
date +%s > "$out/start"
"${cmd[@]}" > "$out/rank0.log" 2>&1
date +%s > "$out/end"
test "$(wc -l < "$out/part0_0.jsonl")" == 300
