#!/usr/bin/env bash
# Enumerate the full grid (main: datasets x methods; ablations on cifar10_a0.1) x seeds {42,84,126}
# and run it, one job per GPU at a time (JOBS_PER_GPU>1 to pack small jobs, e.g. FEMNIST/BloodMNIST).
#
#   bash scripts/run_all.sh                       # everything, GPU 0
#   GPUS="0 1 2 3" bash scripts/run_all.sh        # 4 GPUs
#   FILTER=main/cifar10 bash scripts/run_all.sh   # only configs whose path matches (grep -E)
#   SEEDS="42" DRY=1 bash scripts/run_all.sh      # print the commands only
#   EXTRA="--set data.root=/datasets" bash scripts/run_all.sh
#
# Finished runs (summary.json present) are skipped, so the script can be re-launched after a crash.
set -uo pipefail
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0}
JOBS_PER_GPU=${JOBS_PER_GPU:-1}
SEEDS=${SEEDS:-"42 84 126"}
FILTER=${FILTER:-.}
OUT=${OUT:-runs}
EXTRA=${EXTRA:-}
PY=${PY:-python}
mkdir -p "$OUT/_stdout"

mapfile -t CONFIGS < <( (ls configs/main/*/*.yaml; ls configs/ablation/*.yaml) | grep -E "$FILTER" )
JOBS=()
for c in "${CONFIGS[@]}"; do for s in $SEEDS; do JOBS+=("$c $s"); done; done
echo "[run_all] ${#JOBS[@]} jobs (${#CONFIGS[@]} configs x seeds {$SEEDS}) on GPUs {$GPUS} x $JOBS_PER_GPU"

SLOTS=()
for g in $GPUS; do for ((i = 0; i < JOBS_PER_GPU; i++)); do SLOTS+=("$g"); done; done
declare -A PID_OF
i=0
for job in "${JOBS[@]}"; do
  read -r cfg seed <<<"$job"
  slot=$((i % ${#SLOTS[@]}))
  gpu=${SLOTS[$slot]}
  log="$OUT/_stdout/$(echo "$cfg" | sed 's#configs/##; s#/#__#g; s#.yaml##')__seed${seed}.log"
  cmd="CUDA_VISIBLE_DEVICES=$gpu $PY run_experiment.py --config $cfg --seed $seed --out-root $OUT --skip-existing $EXTRA"
  if [[ -n "${DRY:-}" ]]; then echo "$cmd"; i=$((i + 1)); continue; fi
  if [[ -n "${PID_OF[$slot]:-}" ]]; then wait "${PID_OF[$slot]}"; fi
  echo "[run_all] $(date +%H:%M:%S) gpu$gpu $cfg seed=$seed"
  bash -c "$cmd" >"$log" 2>&1 &
  PID_OF[$slot]=$!
  i=$((i + 1))
done
wait
[[ -n "${DRY:-}" ]] && exit 0
echo "[run_all] done. Failed runs (no summary.json):"
for job in "${JOBS[@]}"; do
  read -r cfg seed <<<"$job"
  grp=$($PY -c "import sys; sys.path.insert(0,'.'); from stalebank.config import load_config, run_dir; c=load_config('$cfg'); c['seed']=$seed; print(run_dir(c,'$OUT'))")
  [[ -f "$grp/summary.json" ]] || echo "  $cfg seed=$seed"
done
