#!/bin/bash
set -euo pipefail
source scripts/local/env.sh
action=${1:?generate or encode}
mode=${2:---dry-run}
[[ $mode == --dry-run || $mode == --run ]]
base="$MOPD_ROOT/scripts/local/qwen3"
out="$MOPD_ROOT/logs/qwen3/state_s42"
export CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_NO_USAGE_STATS=1 PYTHONHASHSEED=42
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY RAY_ADDRESS
case $action in
    generate) cmd=(python -u "$base/state_data.py" generate);;
    encode) cmd=(python -u "$base/state_encode.py");;
    *) exit 2;;
esac
echo "data=$MOPD_ROOT/.cache/qwen3/stage2 teachers=math,code,if out=$out"
for gpu in {0..7}; do
    echo "CUDA_VISIBLE_DEVICES=$gpu ${cmd[*]} --rank $gpu"
    if [[ $mode == --run ]]; then
        mem=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
        (( mem < 256 )) || exit 1
        test ! -e "$out/$action$gpu.log"
    fi
done
[[ $mode == --run ]] || exit 0
pids=()
for gpu in {0..7}; do
    (date +%s; CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" --rank "$gpu"; date +%s) > "$out/$action$gpu.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
