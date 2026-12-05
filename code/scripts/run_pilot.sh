#!/usr/bin/env bash
# Pilot (spec v2): CIFAR-10 Dir 0.1, seed 42, every method x (its server grid) x lr {0.01,0.03,0.1};
# EQUAL TUNING BUDGET by default: <= 18 trials per method (select_best.py --max-trials 18 enforces it);
# selection on validation accuracy at a fixed simulated-time budget, then lock configs/main.
#
#   GPUS="0 1 2 3" bash scripts/run_pilot.sh            # run all 120 trials, then select + lock
#   FILTER=pilot/stalebank bash scripts/run_pilot.sh     # subset (selection still runs on what exists)
#   SELECT_ONLY=1 bash scripts/run_pilot.sh              # only (re)run the selection
#   PILOT_DIR=configs/proto_pilot GPUS=cpu ...           # numpy prototype twin (pipeline test, CPU)
set -uo pipefail
cd "$(dirname "$0")/.."
PILOT_DIR=${PILOT_DIR:-configs/pilot}
GPUS=${GPUS:-0}
JOBS_PER_GPU=${JOBS_PER_GPU:-1}
OUT=${OUT:-runs}
FILTER=${FILTER:-.}
EXTRA=${EXTRA:-}
PY=${PY:-python}
GROUP=${GROUP:-pilot_cifar10_a0.1}
BUDGET_H=${BUDGET_H:-12}
mkdir -p "$OUT/_stdout"

if [[ -z "${SELECT_ONLY:-}" ]]; then
  mapfile -t CONFIGS < <(ls "$PILOT_DIR"/*/*.yaml | grep -E "$FILTER")
  echo "[pilot] ${#CONFIGS[@]} trials on GPUs {$GPUS} x $JOBS_PER_GPU"
  SLOTS=()
  for g in $GPUS; do for ((i = 0; i < JOBS_PER_GPU; i++)); do SLOTS+=("$g"); done; done
  declare -A PID_OF
  i=0
  for cfg in "${CONFIGS[@]}"; do
    slot=$((i % ${#SLOTS[@]}))
    gpu=${SLOTS[$slot]}
    log="$OUT/_stdout/$(echo "$cfg" | sed 's#configs/##; s#/#__#g; s#.yaml##').log"
    [[ "$gpu" == cpu ]] && env_gpu="" || env_gpu="CUDA_VISIBLE_DEVICES=$gpu"
    cmd="$env_gpu $PY run_experiment.py --config $cfg --out-root $OUT --skip-existing --quiet $EXTRA"
    if [[ -n "${DRY:-}" ]]; then echo "$cmd"; i=$((i + 1)); continue; fi
    if [[ -n "${PID_OF[$slot]:-}" ]]; then wait "${PID_OF[$slot]}"; fi
    bash -c "$cmd" >"$log" 2>&1 &
    PID_OF[$slot]=$!
    i=$((i + 1))
  done
  wait
  [[ -n "${DRY:-}" ]] && exit 0
fi
$PY analysis/select_best.py --runs "$OUT" --group "$GROUP" --budget-h "$BUDGET_H" ${SELECT_ARGS:-}
