#!/usr/bin/env bash
# Thuc nghiem chinh, giai doan 1: CIFAR-10 Dir 0.1, 13 phuong phap x 3 seed = 39 run (12 h mo phong).
# Phuong phap ton RAM (EF / bo dem lon) chay 1 job; phan con lai chay JOBS_LIGHT job. Chay lai duoc.
#   WAIT=1 GPUS=0 nohup bash scripts/run_main2.sh > main2.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0}; PY=${PY:-python}; OUT=${OUT:-runs}; JOBS_LIGHT=${JOBS_LIGHT:-2}
SEEDS=${SEEDS:-"42 84 126"}
DS=cifar10_a0.1; G=main2_$DS; P=configs/main2/$DS
HEAVY="stalesync qafel fedbuff_topk ca2fl"
LIGHT="fedbuff fedavgm fadas fedbuff_m selfdistillcore fedasync seafl fedavg fedprox"
mkdir -p "$OUT/_stdout"
exec 9>"$OUT/.main2.lock"
if ! flock -n 9; then echo "[main2] da co mot ban dang chay -> thoat"; exit 1; fi
$PY scripts/make_main2.py || exit 1
NEED_MIB=${NEED_MIB:-6000}
gpu_ok() {
  command -v nvidia-smi >/dev/null || return 0
  for g in $GPUS; do
    free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    (( free >= NEED_MIB )) || { echo "[main2] $(date +%H:%M) GPU $g con ${free} MiB, can ~${NEED_MIB} MiB"; return 1; }
  done
}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run_set() {  # $1 = jobs per GPU, $2 = methods
  local jobs=$1 methods=$2 i=0 slot gpu
  local SLOTS=(); for g in $GPUS; do for ((j=0;j<jobs;j++)); do SLOTS+=("$g"); done; done
  declare -A PID_OF=()
  for seed in $SEEDS; do for m in $methods; do
    [[ -f "$OUT/$G/$m/seed$seed/summary.json" ]] && continue
    slot=$((i % ${#SLOTS[@]})); gpu=${SLOTS[$slot]}
    [[ -n "${PID_OF[$slot]:-}" ]] && wait "${PID_OF[$slot]}"
    if [[ -n "${WAIT:-}" ]]; then until gpu_ok; do sleep 300; done; else gpu_ok || exit 1; fi
    CUDA_VISIBLE_DEVICES=$gpu $PY run_experiment.py --config "$P/$m.yaml" --seed "$seed" --out-root "$OUT" \
      --skip-existing --quiet > "$OUT/_stdout/main2__${m}__seed$seed.log" 2>&1 &
    PID_OF[$slot]=$!; i=$((i+1)); sleep 20
  done; done
  wait
}
if [[ -n "${DRY:-}" ]]; then for s in $SEEDS; do for m in $HEAVY $LIGHT; do echo "$P/$m.yaml seed$s"; done; done; exit 0; fi
run_set 1 "$HEAVY"
run_set "$JOBS_LIGHT" "$LIGHT"
n=0; for s in $SEEDS; do for m in $HEAVY $LIGHT; do n=$((n+1)); done; done
nok=$(ls "$OUT/$G"/*/seed*/summary.json 2>/dev/null | wc -l)
echo "[main2] ket thuc: $nok/$n run co summary.json"
(( nok < n )) && echo "[main2] CO RUN LOI -> chay lai dung lenh nay; xem: grep -l -E 'Error|Killed' $OUT/_stdout/main2__*.log main2.log"
echo "Dong goi:  tar czf main2.tgz $OUT/$G configs/main2 configs/locked2 results/pilot2_selection.md $OUT/_stdout/main2__*.log main2.log"
