#!/bin/bash
set -eu
source scripts/local/env.sh
# Four-GPU, 4096-token runs. P5 fixes optimizer updates, earlier groups fix rollout steps.
if [[ $# -lt 2 || $# -gt 3 || ! "$1" =~ ^(ep1|ep4|g[234]|p4[bc]|p5ep(4|8|16|32)|u256r(1|2|4|8|16|32))(_[a-zA-Z0-9_-]+)?$ ]]; then
    echo "Usage: bash scripts/local/ablation.sh {ep1,ep4,g2,g3,g4,p4b,p4c,p5ep4,p5ep8,p5ep16,p5ep32|u256r{1,2,4,8,16,32}}[_suffix] 0,1,2,3 [--run]" >&2
    exit 2
fi
name=$1
export CUDA_VISIBLE_DEVICES="$2"
mode=${3:---dry-run}
[[ "$mode" == --run || "$mode" == --dry-run ]] || exit 2
[[ "$2" =~ ^[0-9]+(,[0-9]+){3}$ && $(tr ',' '\n' <<< "$2" | sort -u | wc -l) == 4 ]] || exit 2
epochs=4
steps=24
data="$MOPD_ROOT/.cache/p03/natural.parquet"
digest=8bd4b7d6d3282b2bcca03c90203644a770547baf775848d1cf1f4cc390c8c721
out="$MOPD_ROOT/logs/p3/$name"
export MAX_RESPONSE_LENGTH=4096
extra=()
mini=8
save='[model]'
distill=(+actor_rollout_ref.actor.opd_refresh_advantage=True
 '+mt_opd.target_share_domains=[math,code,if]' '+mt_opd.target_share_values=[0.333,0.333,0.334]' +mt_opd.normalize_reward_scale=True)
case "${name%%_*}" in
    ep1) epochs=1 ;;
    u256r*)
        group=${name%%_*}
        epochs=${group#u256r}
        steps=$((256 / epochs))
        mini=16
        save='[model,optimizer,extra]'
        distill=(+mt_opd.sampled_token=True actor_rollout_ref.rollout.log_prob_top_k=0)
        export N_RESPONSES=1 TOTAL_EPOCHS=1
        data="$MOPD_ROOT/.cache/u256/natural.parquet"
        digest=762192509541538c0c395cd84829f13c92cec09768388edcebee3fce52143624
        out="$MOPD_ROOT/logs/u256/$name"
        if [[ "$name" == *_smoke* ]]; then
            steps=1
            export MAX_RESPONSE_LENGTH=128
        fi
        ;;
    p5ep*)
        group=${name%%_*}
        epochs=${group#p5ep}
        steps=$((384 / (16 / 8 * epochs)))
        export N_RESPONSES=1 TOTAL_EPOCHS=1
        data="$MOPD_ROOT/.cache/p5/natural.parquet"
        digest=70818bb8e432f83b00b9a2cff30b831b63f4c1a323b53215c78218864c9d7605
        out="$MOPD_ROOT/logs/p5/u384/$name"
        ;;
    p4b) extra+=(+actor_rollout_ref.actor.reuse_normalization=sample) ;;
    p4c) extra+=(+actor_rollout_ref.actor.reuse_normalization=token) ;;
    g2|g4) extra+=(actor_rollout_ref.actor.policy_loss.loss_mode=cispo_opd) ;;
esac
case "${name%%_*}" in
    g3|g4|p4b) extra+=('+actor_rollout_ref.actor.asym_reuse_domains=[if]' '+actor_rollout_ref.actor.asym_reuse_max_epochs=[1]') ;;
esac
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY RAY_ADDRESS
export no_proxy='*' NO_PROXY='*' RAY_DEDUP_LOGS=0 RAY_USAGE_STATS_ENABLED=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export NCCL_SOCKET_IFNAME=eth01 GLOO_SOCKET_IFNAME=eth01 NCCL_IB_DISABLE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V1=1
export TRAIN_BATCH_SIZE=16 MAX_PROMPT_LENGTH=1024
export EXPERIMENT_NAME="$name"
model="$MOPD_ROOT/models/Open-MOPD-SmolLM3-3B"
args=(--model "$model-MixSFT" --teacher "$model-RL-Math" --teacher "$model-RL-Code" --teacher "$model-RL-IF" --domains math,code,if --train "$data" --val "$data" --gpus 4 --output "$out")
opts=(data.seed=42 data.shuffle=False data.dataloader_num_workers=0 data.filter_overlong_prompts=False
 trainer.data_proto_dump.enable=False trainer.data_proto_dump.dir="$out/batches"
 actor_rollout_ref.actor.ppo_epochs="$epochs" "${distill[@]}"
 actor_rollout_ref.actor.optim.lr=1.5e-6 actor_rollout_ref.actor.use_torch_compile=False
 actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.rollout.tensor_model_parallel_size=1
 actor_rollout_ref.rollout.enforce_eager=True actor_rollout_ref.rollout.gpu_memory_utilization=0.34
 actor_rollout_ref.rollout.max_num_seqs=12 actor_rollout_ref.rollout.max_num_batched_tokens=5120 actor_rollout_ref.actor.ppo_mini_batch_size="$mini"
 reward_model.model.use_remove_padding=True reward_model.model.input_tokenizer=null reward_model.model.fsdp_config.param_offload=True
 trainer.total_training_steps="$steps" trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq="$steps" actor_rollout_ref.actor.checkpoint.save_contents="$save" trainer.resume_mode=disable
 ray_kwargs.ray_init.num_cpus=12 +ray_kwargs.ray_init.include_dashboard=False +ray_kwargs.ray_init.object_store_memory=1073741824
 hydra.run.dir="$out/hydra" "${extra[@]}")
if [[ "$mode" == --dry-run ]]; then
    exec bash scripts/local/mt_opd.sh "${args[@]}" --dry-run -- "${opts[@]}"
fi
echo "$digest  $data" | sha256sum -c -
mkdir -p "$(dirname "$out")"
mkdir "$out" || { echo "Use a fresh run suffix" >&2; exit 2; }
export RAY_TMPDIR
RAY_TMPDIR=$(mktemp -d /tmp/mopd-XXXXXX)
echo "$RAY_TMPDIR" > "$out/raydir"
echo "$CUDA_VISIBLE_DEVICES" > "$out/gpus"
bash scripts/local/mt_opd.sh "${args[@]}" --dry-run -- "${opts[@]}" >"$out/command.log"
export HYDRA_FULL_ERROR=1
date +%s >"$out/start"
rc=0
bash scripts/local/mt_opd.sh "${args[@]}" --run -- "${opts[@]}" >"$out/train.log" 2>&1 || rc=$?
date +%s >"$out/end"
echo "$rc" >"$out/status"
exit "$rc"
