#!/usr/bin/env bash
# Pilot v2 (spec v3): 132 trial, CO tinh thoi gian tai xuong. Chay lai duoc (bo qua run da co summary.json).
#   python scripts/make_pilot2.py                                   # sinh configs/pilot2 (chay 1 lan)
#   WAIT=1 GPUS="0" JOBS_PER_GPU=1 nohup bash scripts/run_pilot2.sh > pilot2.log 2>&1 &
#   SELECT_ONLY=1 bash scripts/run_pilot2.sh                        # chi chon cau hinh tot nhat
#   FILTER="stalesync|fedbuff_topk|qafel" ...                       # chay mot phan
set -uo pipefail
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0}; JOBS_PER_GPU=${JOBS_PER_GPU:-1}; PY=${PY:-python}; OUT=${OUT:-runs}
FILTER=${FILTER:-.}
G=pilot2_cifar10_a0.1
P=configs/pilot2
ORDER="stalesync fedbuff_topk qafel fedbuff ca2fl fedavgm fadas fedbuff_m fedasync seafl selfdistillcore fedavg fedprox"
mkdir -p "$OUT/_stdout" results
exec 9>"$OUT/.pilot2.lock"
if ! flock -n 9; then echo "[pilot2] da co mot ban dang chay -> thoat"; exit 1; fi
NEED_MIB=${NEED_MIB:-6000}
gpu_ok() {
  command -v nvidia-smi >/dev/null || return 0
  for g in $GPUS; do
    free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    (( free >= NEED_MIB )) || { echo "[pilot2] $(date +%H:%M) GPU $g con ${free} MiB, can ~${NEED_MIB} MiB"; return 1; }
  done
}
if [[ -z "${SELECT_ONLY:-}" ]]; then
  $PY scripts/make_pilot2.py > /dev/null
  CONFIGS=()
  for m in $ORDER; do while IFS= read -r c; do CONFIGS+=("$c"); done < <(ls "$P/$m"/*.yaml | grep -E "$FILTER"); done
  echo "[pilot2] ${#CONFIGS[@]} trial tren GPU {$GPUS} x $JOBS_PER_GPU"
  [[ -n "${DRY:-}" ]] && { printf '%s\n' "${CONFIGS[@]}"; exit 0; }
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  SLOTS=(); for g in $GPUS; do for ((i=0;i<JOBS_PER_GPU;i++)); do SLOTS+=("$g"); done; done
  declare -A PID_OF; i=0
  for cfg in "${CONFIGS[@]}"; do
    name=$(basename "$(dirname "$cfg")")__$(basename "$cfg" .yaml)
    if [[ -f "$OUT/$G/$name/seed42/summary.json" ]]; then continue; fi
    slot=$((i % ${#SLOTS[@]})); gpu=${SLOTS[$slot]}
    [[ -n "${PID_OF[$slot]:-}" ]] && wait "${PID_OF[$slot]}"
    if [[ -n "${WAIT:-}" ]]; then until gpu_ok; do sleep 300; done; else gpu_ok || exit 1; fi
    CUDA_VISIBLE_DEVICES=$gpu $PY run_experiment.py --config "$cfg" --out-root "$OUT" --skip-existing --quiet \
      > "$OUT/_stdout/pilot2__$name.log" 2>&1 &
    PID_OF[$slot]=$!; i=$((i+1)); sleep 20
  done
  wait
  nok=$(ls "$OUT/$G"/*/seed42/summary.json 2>/dev/null | wc -l)
  echo "[pilot2] ket thuc: $nok/${#CONFIGS[@]} run co summary.json"
  (( nok < ${#CONFIGS[@]} )) && echo "[pilot2] CO RUN LOI -> chay lai dung lenh nay; xem: grep -l Error $OUT/_stdout/pilot2__*.log"
fi
$PY analysis/select_best.py --runs "$OUT" --group "$G" --budget-h 12 --window 5 --max-trials ${MAX_TRIALS:-19} \
    --locked-dir configs/locked2 --report results/pilot2_selection.md --no-regen
echo "Dong goi:  tar czf pilot2.tgz --exclude=steps.jsonl $OUT/$G results/pilot2_selection.md configs/locked2"
