#!/usr/bin/env bash
set -euo pipefail
source scripts/local/env.sh
first=${1:?0 or 4}
mode=${2:---dry-run}
suite=${3:-original}
case "$first" in
    0) groups=(1 32); cards=0,1,2,3 ;;
    4) groups=(2 4 8 16); cards=4,5,6,7 ;;
    *) exit 2 ;;
esac
[[ $mode == --dry-run || $mode == --run ]]
d=scripts/local/qwen3
base=logs/qwen3/stage2
suffix=
case "$suite" in
    original) eval_groups=(1 2 4 8 16 32); logs=$base ;;
    refresh)
        if [[ $first == 0 ]]; then groups=(32 256); else groups=(64 128); fi
        eval_groups=(32 64 128 256)
        logs="$base/refresh"
        suffix=_refresh
        ;;
    extended)
        if [[ $first == 0 ]]; then groups=(64); else groups=(256 128); fi
        eval_groups=(64 256 128)
        logs="$base/extended"
        ;;
    *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
if [[ $mode == --run ]]; then
    if [[ $suite == refresh ]]; then test -s "$logs/smoke.ok"; else test -s "$base/smoke.ok"; fi
    mkdir -p "$logs"
    trap 'echo "$?" > "$logs/lane$first.status"' EXIT
fi
for r in "${groups[@]}"; do
    tag=r${r}${suffix}
    run="$base/$tag"
    echo "$(date -Is) $mode training $tag GPUs $cards"
    bash "$d/train.sh" "$tag" "$cards" --dry-run
    if [[ $mode == --run ]]; then
        if [[ ! -f "$run/ready" ]]; then
            if [[ ! -f "$run/status" ]]; then
                bash "$d/train.sh" "$tag" "$cards" --run
            fi
            python "$d/audit.py" "$tag" | tee "$run/audit.json"
            touch "$run/ready"
        fi
    fi
done
rc=0
for r in "${eval_groups[@]}"; do
    tag=r${r}${suffix}
    run="$base/$tag"
    if [[ $mode == --run ]]; then
        [[ -f "$run/ready" ]] || continue
        if ! mkdir "$run/claimed" 2>/dev/null; then continue; fi
        echo "$first" > "$run/claimed/lane"
    fi
    echo "$(date -Is) $mode evaluation $tag GPUs $cards"
    bash "$d/evaluate.sh" "$tag" "$first" --dry-run
    if [[ $mode == --run ]]; then
        bash "$d/evaluate.sh" "$tag" "$first" --run || rc=1
        echo "$(date -Is) $tag evaluation finished"
    fi
done
exit "$rc"
