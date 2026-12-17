#!/usr/bin/env bash
# Run from the repository root. Each lane owns a separate set of four GPUs.
set -euo pipefail
source scripts/local/env.sh
first=${1:?Expected starting GPU 0 or 4}
mode=${2:---dry-run}
case "$first" in
    0) groups=(1) ;;
    4) groups=(32 16 8 4 2) ;;
    *) exit 2 ;;
esac
[[ $mode == --run || $mode == --dry-run ]] || exit 2
gpus="$first,$((first+1)),$((first+2)),$((first+3))"
root=logs/u256
d=scripts/local/paired_eval
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
if [[ $mode == --run ]]; then
    trap 'echo "$?" > "$root/lane$first.status"' EXIT
    test -s "$root/jail.path"
fi
for r in "${groups[@]}"; do
    tag=u256r$r
    echo "$(date -Is) $mode train $tag GPUs $gpus"
    bash scripts/local/ablation.sh "$tag" "$gpus" --dry-run
    if [[ $mode == --run ]]; then
        bash scripts/local/ablation.sh "$tag" "$gpus" --run
        python "$d/u256_audit.py" "$tag" | tee "$root/$tag/audit.json"
        touch "$root/$tag/ready"
    fi
done
[[ $mode == --run ]] || exit 0
# Once training on this lane finishes, claim completed runs atomically.
# Each lane also sees all its own runs, even if the other lane finished earlier.
failures=0
for r in 1 2 4 8 16 32; do
    tag=u256r$r
    run="$root/$tag"
    [[ -f "$run/ready" ]] || continue
    if ! mkdir "$run/evaluation" 2>/dev/null; then continue; fi
    echo "$(date -Is) evaluate $tag GPUs $gpus"
    echo "$gpus" > "$run/evaluation/gpus"
    rc=0
    if bash "$d/merge.sh" "$tag" "$root" "$((256/r))" > "$run/evaluation/merge.log" 2>&1 &&
       bash "$d/eval.sh" "$tag" "$first" 4 --u256 &&
       python -u "$d/u256_score.py" "$tag" "$(cat "$root/jail.path")" > "$run/evaluation/score.log" 2>&1; then
        cp "logs/p2/$tag/summary.json" "$run/evaluation/"
    else
        rc=$?
        failures=1
    fi
    echo "$rc" > "$run/evaluation/status"
    echo "$(date -Is) evaluated $tag exit=$rc"
done
exit "$failures"
