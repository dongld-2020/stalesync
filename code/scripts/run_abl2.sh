#!/usr/bin/env bash
# Ablation (spec v3), CIFAR-10 Dir 0.1: 41 run. Factor "mode" chay 3 seed, con lai seed 42.
# Moi run 1 job (phan lon co EF, ~7 GB RAM). Chay lai duoc.
#   WAIT=1 GPUS=0 nohup bash scripts/run_abl2.sh > abl2.log 2>&1 &
#   FILTER=mode bash scripts/run_abl2.sh        # chi mot factor
set -uo pipefail
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0}; PY=${PY:-python}; OUT=${OUT:-runs}; FILTER=${FILTER:-.}
DS=cifar10_a0.1; G=abl2_$DS; P=configs/abl2
THREE_SEED="mode"
ORDER="mode Kdown Kup ef special extra ratio clients conc"
mkdir -p "$OUT/_stdout"
exec 9>"$OUT/.abl2.lock"
if ! flock -n 9; then echo "[abl2] da co mot ban dang chay -> thoat"; exit 1; fi
$PY scripts/make_abl2.py > /dev/null || exit 1
NEED_MIB=${NEED_MIB:-6000}
gpu_ok() {
  command -v nvidia-smi >/dev/null || return 0
  for g in $GPUS; do
    free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    (( free >= NEED_MIB )) || { echo "[abl2] $(date +%H:%M) GPU $g con ${free} MiB, can ~${NEED_MIB} MiB"; return 1; }
  done
}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
JOBS=()
for f in $ORDER; do
  [[ -d "$P/$f" ]] || continue
  seeds=42; [[ " $THREE_SEED " == *" $f "* ]] && seeds="42 84 126"
  for cfg in "$P/$f"/*.yaml; do
    echo "$f/$(basename "$cfg")" | grep -qE "$FILTER" || continue
    for s in $seeds; do JOBS+=("$cfg|$s|${f}__$(basename "$cfg" .yaml)"); done
  done
done
echo "[abl2] ${#JOBS[@]} run"
if [[ -n "${DRY:-}" ]]; then printf '%s\n' "${JOBS[@]}"; exit 0; fi
for j in "${JOBS[@]}"; do
  IFS='|' read -r cfg seed name <<<"$j"
  [[ -f "$OUT/$G/$name/seed$seed/summary.json" ]] && continue
  if [[ -n "${WAIT:-}" ]]; then until gpu_ok; do sleep 300; done; else gpu_ok || exit 1; fi
  CUDA_VISIBLE_DEVICES=${GPUS%% *} $PY run_experiment.py --config "$cfg" --seed "$seed" \
    --set "experiment.name=$name" --out-root "$OUT" --skip-existing --quiet \
    > "$OUT/_stdout/abl2__${name}__seed$seed.log" 2>&1
done
nok=$(ls "$OUT/$G"/*/seed*/summary.json 2>/dev/null | wc -l)
echo "[abl2] ket thuc: $nok/${#JOBS[@]} run co summary.json"
(( nok < ${#JOBS[@]} )) && echo "[abl2] CO RUN LOI -> chay lai dung lenh nay; xem: grep -l -E 'Error|Killed' $OUT/_stdout/abl2__*.log"
echo "Dong goi:  tar czf abl2.tgz --exclude=steps.jsonl $OUT/$G configs/abl2 $OUT/_stdout/abl2__*.log abl2.log"
