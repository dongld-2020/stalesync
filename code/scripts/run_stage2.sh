#!/usr/bin/env bash
# Stage 2 (spec v3): FEMNIST (200 writer tu nhien) + CIFAR-100 Dir 0.3, 7 phuong phap, 3 seed.
#   buoc 1: pilot lr tren FEMNIST (21 run, seed 42) -> chon va khoa vao configs/locked_femnist
#   buoc 2: thuc nghiem chinh CIFAR-100 roi FEMNIST (42 run)
# Moi run 1 job. Chay lai duoc.
#   WAIT=1 GPUS=0 nohup bash scripts/run_stage2.sh > stage2.log 2>&1 &
#   STEP=pilot ... / STEP=main ...        # chi chay mot buoc
set -uo pipefail
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0}; PY=${PY:-python}; OUT=${OUT:-runs}; STEP=${STEP:-all}
SEEDS=${SEEDS:-"42 84 126"}
METHODS="stalesync qafel fedbuff_topk ca2fl fadas fedbuff fedavgm"
mkdir -p "$OUT/_stdout" results
exec 9>"$OUT/.stage2.lock"
if ! flock -n 9; then echo "[stage2] da co mot ban dang chay -> thoat"; exit 1; fi
NEED_MIB=${NEED_MIB:-6000}
gpu_ok() {
  command -v nvidia-smi >/dev/null || return 0
  for g in $GPUS; do
    free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    (( free >= NEED_MIB )) || { echo "[stage2] $(date +%H:%M) GPU $g con ${free} MiB, can ~${NEED_MIB} MiB"; return 1; }
  done
}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
one() {  # $1 config, $2 seed, $3 log name
  [[ -n "${DRY:-}" ]] && { echo "$1 seed$2"; return 0; }
  if [[ -n "${WAIT:-}" ]]; then until gpu_ok; do sleep 300; done; else gpu_ok || exit 1; fi
  CUDA_VISIBLE_DEVICES=${GPUS%% *} $PY run_experiment.py --config "$1" --seed "$2" --out-root "$OUT" \
    --skip-existing --quiet > "$OUT/_stdout/stage2__$3.log" 2>&1
}
if [[ "$STEP" == all || "$STEP" == pilot ]]; then
  $PY scripts/make_stage2.py --what pilot || exit 1
  n=0; for m in $METHODS; do for cfg in configs/pilot_femnist/$m/*.yaml; do n=$((n+1)); done; done
  echo "[stage2] pilot FEMNIST: $n trial"
  for m in $METHODS; do for cfg in configs/pilot_femnist/$m/*.yaml; do
    name="pilot_femnist__${m}__$(basename "$cfg" .yaml)"
    [[ -f "$OUT/pilot_femnist/${m}__$(basename "$cfg" .yaml)/seed42/summary.json" ]] && continue
    one "$cfg" 42 "$name"
  done; done
  [[ -n "${DRY:-}" ]] || $PY analysis/select_best.py --runs "$OUT" --group pilot_femnist --budget-h 12 \
      --window 5 --max-trials 3 --locked-dir configs/locked_femnist --report results/pilot_femnist_selection.md --no-regen
fi
if [[ "$STEP" == all || "$STEP" == main ]]; then
  $PY scripts/make_stage2.py --what main || exit 1
  for ds in cifar100_a0.3 femnist; do
    [[ -d configs/main2/$ds ]] || { echo "[stage2] thieu configs/main2/$ds -> bo qua"; continue; }
    for seed in $SEEDS; do for m in $METHODS; do
      [[ -f "$OUT/main2_$ds/$m/seed$seed/summary.json" ]] && continue
      one "configs/main2/$ds/$m.yaml" "$seed" "main2_${ds}__${m}__seed$seed"
    done; done
  done
fi
[[ -n "${DRY:-}" ]] && exit 0
np=$(ls "$OUT"/pilot_femnist/*/seed42/summary.json 2>/dev/null | wc -l)
nm=$(ls "$OUT"/main2_cifar100_a0.3/*/seed*/summary.json "$OUT"/main2_femnist/*/seed*/summary.json 2>/dev/null | wc -l)
echo "[stage2] ket thuc: pilot $np/21, main $nm/42"
(( np < 21 || nm < 42 )) && echo "[stage2] CHUA DU -> chay lai dung lenh nay; xem: grep -l -E 'Error|Killed' $OUT/_stdout/stage2__*.log"
echo "Dong goi:  tar czf stage2.tgz --exclude=steps.jsonl $OUT/main2_cifar100_a0.3 $OUT/main2_femnist $OUT/pilot_femnist results/pilot_femnist_selection.md configs/locked_femnist configs/main2 stage2.log"
