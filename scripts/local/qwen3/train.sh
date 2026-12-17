#!/usr/bin/env bash
# Run from repository root, e.g. bash scripts/local/qwen3/train.sh r2_smoke 0,1,2,3 --dry-run
set -euo pipefail
source scripts/local/env.sh
tag=${1:?group}
cards=${2:?four visible GPUs}
mode=${3:---dry-run}
[[ $tag =~ ^r(1|2|4|8|16|32|64|128|256)(_refresh|_b48)?(_smoke[0-9]*)?$ && ( $mode == --dry-run || $mode == --run ) ]]
r=${BASH_REMATCH[1]}
[[ $cards =~ ^[0-9]+(,[0-9]+){3}$ && $(tr ',' '\n' <<< "$cards" | sort -u | wc -l) == 4 ]]
steps=$((256/r))
if [[ $tag == *_smoke* ]]; then steps=1; fi
base="$MOPD_ROOT/logs/qwen3/stage2"
out="$base/$tag"
data="$MOPD_ROOT/.cache/qwen3/stage2/train.parquet"
batch=16
save=$steps
checks="$base/data.sha256"
if [[ $tag == *_b48* ]]; then
    [[ $r == 1 || $r == 2 ]]
    batch=48
    steps=$((160/r))
    save=$((32/r))
    split=train
    if [[ $tag == *_smoke* ]]; then steps=1; save=1; split=smoke; fi
    data="$MOPD_ROOT/.cache/qwen3/b48_mask/$split.parquet"
    checks="$MOPD_ROOT/logs/qwen3/b48_mask/data.sha256"
fi
student="$MOPD_ROOT/models/qwen3/Qwen3-1.7B"
export CUDA_VISIBLE_DEVICES="$cards" CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH"
export N_RESPONSES=1 TOTAL_EPOCHS=1 TRAIN_BATCH_SIZE="$batch" MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=8192
export EXPERIMENT_NAME="qwen3_$tag" PYTHONHASHSEED=42
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY RAY_ADDRESS
export no_proxy='*' NO_PROXY='*' RAY_DEDUP_LOGS=0 RAY_USAGE_STATS_ENABLED=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export NCCL_SOCKET_IFNAME=eth01 GLOO_SOCKET_IFNAME=eth01 NCCL_IB_DISABLE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V1=1 VLLM_NO_USAGE_STATS=1
args=(--model "$student" --domains math,code,if --train "$data" --val "$data" --gpus 4 --output "$out")
for domain in math code if; do args+=(--teacher "$MOPD_ROOT/.cache/qwen3/$domain"); done
opts=(data.seed=42 data.shuffle=False data.dataloader_num_workers=0 data.filter_overlong_prompts=False
 +data.apply_chat_template_kwargs.enable_thinking=False
 trainer.data_proto_dump.enable=False trainer.data_proto_dump.dir="$out/batches"
 actor_rollout_ref.actor.ppo_epochs="$r" +mt_opd.sampled_token=True actor_rollout_ref.rollout.log_prob_top_k=0
 +mt_opd.response_trace_path="$out/responses.jsonl" +actor_rollout_ref.rollout.seed=42
 'actor_rollout_ref.rollout.stop_token_ids=[151645,151643]'
 actor_rollout_ref.actor.optim.lr=1.5e-6 actor_rollout_ref.actor.use_torch_compile=False
 actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.rollout.tensor_model_parallel_size=1
 actor_rollout_ref.rollout.enforce_eager=True actor_rollout_ref.rollout.gpu_memory_utilization=0.34
 actor_rollout_ref.rollout.max_num_seqs=12 actor_rollout_ref.rollout.max_num_batched_tokens=9216
 actor_rollout_ref.actor.ppo_mini_batch_size="$batch"
 trainer.total_training_steps="$steps" trainer.test_freq=-1 trainer.save_freq="$save"
 'actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra]' trainer.resume_mode=disable
 ray_kwargs.ray_init.num_cpus=12 +ray_kwargs.ray_init.include_dashboard=False +ray_kwargs.ray_init.object_store_memory=1073741824
 hydra.run.dir="$out/hydra")
if [[ $tag == *_b48* ]]; then
    opts+=(+mt_opd.mask_truncated=True)
elif [[ $tag == *_refresh* ]]; then
    opts+=(+actor_rollout_ref.actor.opd_refresh_advantage=True)
fi
launch() { bash scripts/local/mt_opd.sh "${args[@]}" "$1" -- "${opts[@]}"; }
if [[ $mode == --dry-run ]]; then
    launch --dry-run
    echo "GPU=$cards steps=$steps R=$r"
    exit 0
fi
sha256sum -c "$checks"
for gpu in ${cards//,/ }; do
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    (( used < 256 )) || { echo "GPU $gpu busy"; exit 1; }
done
mkdir "$out"
export RAY_TMPDIR HYDRA_FULL_ERROR=1
RAY_TMPDIR=$(mktemp -d /tmp/q3-XXXXXX)
echo "$RAY_TMPDIR" > "$out/raydir"
echo "$cards" > "$out/gpus"
launch --dry-run > "$out/command.log"
nvidia-smi -i "$cards" --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,nounits -l 5 > "$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
date +%s > "$out/start"
rc=0
launch --run > "$out/train.log" 2>&1 || rc=$?
date +%s > "$out/end"
echo "$rc" > "$out/status"
exit "$rc"
