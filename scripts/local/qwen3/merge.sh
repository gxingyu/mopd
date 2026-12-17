#!/usr/bin/env bash
set -euo pipefail
source scripts/local/env.sh
tag=${1:?group}
base=logs/qwen3/stage2/$tag
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
step=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["rollouts"])' "$base/audit.json")
dest=".cache/qwen3/stage2/$tag"
test ! -e "$dest"
source_run="$base"
if [[ $tag == *_b48_u* ]]; then source_run="${base%_u*}"; fi
python -m verl.model_merger merge --backend fsdp --local_dir "$source_run/checkpoints/global_step_$step/actor" --target_dir "$dest"
python scripts/local/qwen3/stage2_eval.py "$tag" verify
