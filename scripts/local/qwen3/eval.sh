#!/usr/bin/env bash
# Run from the repository root. Each job owns one explicitly assigned A800.
set -euo pipefail
source scripts/local/env.sh
action=${1:?probe or generate}
mode=${2:---dry-run}
[[ $mode == --dry-run || $mode == --run ]]
base="$MOPD_ROOT/scripts/local/qwen3"
out="$MOPD_ROOT/logs/qwen3/stage1"
export CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_NO_USAGE_STATS=1 PYTHONHASHSEED=42
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY RAY_ADDRESS
if [[ $action == probe ]]; then
    roles=(math code if)
    cards=(3 4 7)
elif [[ $action == generate ]]; then
    roles=(student student student math code code code if)
    cards=(0 1 2 3 4 5 6 7)
else
    exit 2
fi
run="$out/$action"
echo "teachers=math,code,if data=$MOPD_ROOT/datasets/qwen3_clean/eval out=$run"
echo "enable_thinking=False stop_token_ids=151645,151643"
if [[ $mode == --run ]]; then
    if [[ $action == generate ]]; then
        for gpu in 3 4 7; do test "$(cat "$out/probe/$gpu.status")" = 0; done
    fi
    for gpu in "${cards[@]}"; do
        mem=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
        if (( mem > 256 )); then echo "GPU $gpu busy"; exit 1; fi
    done
    mkdir -p "$out"
    mkdir "$run"
fi
declare -A ranks=()
for i in "${!cards[@]}"; do
    gpu=${cards[i]}
    role=${roles[i]}
    model="$MOPD_ROOT/.cache/qwen3/$role"
    if [[ $role == student ]]; then model="$MOPD_ROOT/models/qwen3/Qwen3-1.7B"; fi
    test -s "$model/config.json"
    for f in "$model"/model*.safetensors; do test -s "$f"; done
    cmd=(python -u "$base/generate.py" "$role")
    if [[ $action == probe ]]; then
        cmd+=(--probe)
    else
        world=0
        for name in "${roles[@]}"; do if [[ $name == "$role" ]]; then ((++world)); fi; done
        rank=${ranks[$role]:-0}
        ranks[$role]=$((rank+1))
        cmd+=(--rank "$rank" --world "$world")
    fi
    printf 'model=%s CUDA_VISIBLE_DEVICES=%s ' "$model" "$gpu"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if [[ $mode == --run ]]; then
        (
            rc=0
            date +%s > "$run/$gpu.start"
            CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" > "$run/$gpu.log" 2>&1 || rc=$?
            date +%s > "$run/$gpu.end"
            echo "$rc" > "$run/$gpu.status"
        ) &
    fi
done
if [[ $mode == --dry-run ]]; then exit 0; fi
wait
for gpu in "${cards[@]}"; do test "$(cat "$run/$gpu.status")" = 0; done
