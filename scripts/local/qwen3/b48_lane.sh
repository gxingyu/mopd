#!/usr/bin/env bash
# One lane owns its four GPUs from training through checkpoint evaluation.
set -euo pipefail
source scripts/local/env.sh
r=${1:?1 or 2}
mode=${2:---dry-run}
case "$r" in
    1) cards=0,1,2,3; first=0 ;;
    2) cards=4,5,6,7; first=4 ;;
    *) exit 2 ;;
esac
[[ $mode == --dry-run || $mode == --run || $mode == --eval-only ]]
tag="r${r}_b48"
q=scripts/local/qwen3
root=logs/qwen3/stage2
o=logs/qwen3/b48_mask
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONHASHSEED=42 TOKENIZERS_PARALLELISM=false
updates=(160 64 128)
bash "$q/train.sh" "$tag" "$cards" --dry-run
for u in "${updates[@]}"; do
    echo "U$u source=$PWD/$root/$tag/checkpoints/global_step_$((u/r))/actor"
    bash "$q/evaluate.sh" "${tag}_u$u" "$first" --dry-run
done
[[ $mode != --dry-run ]] || exit 0
trap 'echo "$?" > "$o/lane$r.status"' EXIT
if [[ $mode == --run ]]; then
    sha256sum --quiet -c "$o/smoke.sha256" "$o/source.sha256"
    test -f "$(cat "$o/jail.path")/worker.py"
    echo "$(date -Is) training $tag $cards"
    bash "$q/train.sh" "$tag" "$cards" --run
fi
echo "$(date -Is) auditing $tag"
python "$q/b48_results.py" "$tag"
rc=0
for u in "${updates[@]}"; do
    name="${tag}_u$u"
    ev="$root/$name/evaluation"
    if [[ ! -d $ev ]]; then
        echo "$(date -Is) evaluating $name $cards"
        bash "$q/evaluate.sh" "$name" "$first" --run || { rc=1; continue; }
    fi
    python "$q/b48_results.py" "$tag" --summarize "$u" || rc=1
done
echo "$(date -Is) finished $tag rc=$rc"
exit "$rc"
