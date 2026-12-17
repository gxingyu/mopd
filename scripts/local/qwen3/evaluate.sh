#!/usr/bin/env bash
set -euo pipefail
source scripts/local/env.sh
tag=${1:?group}
first=${2:?0 or 4}
mode=${3:---dry-run}
[[ $tag =~ ^r(1|2|4|8|16|32|64|128|256)(_refresh)?$ || $tag =~ ^r[12]_b48_u(64|128|160)$ ]]
[[ ( $first == 0 || $first == 4 ) && ( $mode == --run || $mode == --dry-run ) ]]
d="$MOPD_ROOT/scripts/local/qwen3"
root="$MOPD_ROOT/logs/qwen3/stage2"
out="$root/$tag/evaluation"
export CUDA_VISIBLE_DEVICES="" CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_NO_USAGE_STATS=1 PYTHONHASHSEED=42
export OPENOPD_IFBENCH_REPO="$MOPD_ROOT/.cache/p2/IFBench-36e538d6c7fd293a810c662db36f2e359f87855d"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY RAY_ADDRESS
echo "model=$MOPD_ROOT/.cache/qwen3/stage2/$tag data=$MOPD_ROOT/datasets/qwen3_clean/eval out=$out"
echo 'teachers=math,code,if enable_thinking=False stops=[151645,151643] response=16384'
if [[ $mode == --run ]]; then
    test -s "$root/$tag/audit.json"
    mkdir "$out"
    trap 'echo "$?" > "$out/status"' EXIT
    jail="$root/jail.path"
    if [[ $tag == *_b48_u* ]]; then
        jail="$MOPD_ROOT/logs/qwen3/b48_mask/jail.path"
        test -f "$(cat "$jail")/worker.py"
    fi
    cp "$jail" "$out/"
    bash "$d/merge.sh" "$tag" > "$out/merge.log" 2>&1
    for gpu in $(seq "$first" "$((first+3))"); do
        used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
        (( used < 256 )) || { echo "GPU $gpu busy"; exit 1; }
    done
fi
for rank in 0 1 2 3; do
    gpu=$((first+rank))
    cmd=(python -Bu "$d/stage2_eval.py" "$tag" generate --rank "$rank")
    echo "CUDA_VISIBLE_DEVICES=$gpu ${cmd[*]}"
    if [[ $mode == --run ]]; then
        (
            rc=0
            date +%s > "$out/$gpu.start"
            CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" > "$out/$gpu.log" 2>&1 || rc=$?
            date +%s > "$out/$gpu.end"
            echo "$rc" > "$out/$gpu.status"
        ) &
    fi
done
[[ $mode == --run ]] || exit 0
wait
for gpu in $(seq "$first" "$((first+3))"); do test "$(cat "$out/$gpu.status")" = 0; done
unshare --net python -Bu "$d/stage2_eval.py" "$tag" grade > "$out/score.log" 2>&1
date +%s > "$out/end"
