#!/bin/bash
set -eu
source scripts/local/env.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
tag=$1
step=${3:-24}
[[ "$step" =~ ^[1-9][0-9]*$ ]] || exit 2
src=${2:-logs/p1}/$tag/checkpoints/global_step_$step/actor
python -m verl.model_merger merge --backend fsdp --local_dir "$src" --target_dir ".cache/p2/$tag"
