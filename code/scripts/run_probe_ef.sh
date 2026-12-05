#!/usr/bin/env bash
# Probe (sau pilot v1): StaleBank CO error feedback, va FedBuff+top-K o K = 5% (mep luoi).
# 8 run, CIFAR-10 Dir 0.1, seed 42, cung mo phong nhu pilot. Ket qua: runs/probe_ef_cifar10_a0.1/
#   GPUS="0" JOBS_PER_GPU=2 bash scripts/run_probe_ef.sh
set -uo pipefail
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0}; JOBS_PER_GPU=${JOBS_PER_GPU:-2}; PY=${PY:-python}; OUT=${OUT:-runs}
G=probe_ef_cifar10_a0.1
P=configs/pilot
# name | base pilot config | extra overrides
JOBS=(
 "sb_K10_lf0.8_ef1_lr0.03|$P/stalebank/K10_lf0.8__lr0.03.yaml|compression.error_feedback=true"
 "sb_K10_lf0.8_ef1_lr0.1|$P/stalebank/K10_lf0.8__lr0.1.yaml|compression.error_feedback=true"
 "sb_K10_lf0.9_ef1_lr0.03|$P/stalebank/K10_lf0.9__lr0.03.yaml|compression.error_feedback=true"
 "sb_K10_lf0.9_ef1_lr0.1|$P/stalebank/K10_lf0.9__lr0.1.yaml|compression.error_feedback=true"
 "sb_K5_lf0.8_ef1_lr0.03|$P/stalebank/K10_lf0.8__lr0.03.yaml|compression.error_feedback=true compression.topk=0.05"
 "sb_K10_lf0.5const_ef1_lr0.03|$P/stalebank/K10_lf0.8__lr0.03.yaml|compression.error_feedback=true strategy.params.l_final=0.5"
 "fbtk_K5_ef1_lr0.03|$P/fedbuff_topk/K10_ef1__lr0.03.yaml|compression.topk=0.05"
 "fbtk_K5_ef1_lr0.1|$P/fedbuff_topk/K10_ef1__lr0.1.yaml|compression.topk=0.05"
)
mkdir -p "$OUT/_stdout"
# chi cho phep MOT ban script chay cung luc (tranh 2 tien trinh ghi chung mot thu muc run)
exec 9>"$OUT/.probe_ef.lock"
if ! flock -n 9; then echo "[probe] da co mot ban dang chay -> thoat"; exit 1; fi
# can du VRAM trong truoc khi chay (EF giu phan du cua 100 client tren GPU)
if command -v nvidia-smi >/dev/null && [[ -z "${DRY:-}" ]]; then
  for g in $GPUS; do
    free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    need=$((9000 * JOBS_PER_GPU))
    if (( free < need )); then echo "[probe] GPU $g chi con ${free} MiB trong, can ~${need} MiB -> dung"; exit 1; fi
  done
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SLOTS=(); for g in $GPUS; do for ((i=0;i<JOBS_PER_GPU;i++)); do SLOTS+=("$g"); done; done
declare -A PID_OF; i=0
for j in "${JOBS[@]}"; do
  IFS='|' read -r name cfg extra <<<"$j"
  sets="--set experiment.group=$G --set experiment.name=$name --set run.log_steps=true"
  for kv in $extra; do sets="$sets --set $kv"; done
  slot=$((i % ${#SLOTS[@]})); gpu=${SLOTS[$slot]}
  cmd="CUDA_VISIBLE_DEVICES=$gpu $PY run_experiment.py --config $cfg $sets --out-root $OUT --skip-existing --quiet"
  if [[ -n "${DRY:-}" ]]; then echo "$cmd"; i=$((i+1)); continue; fi
  [[ -n "${PID_OF[$slot]:-}" ]] && wait "${PID_OF[$slot]}"
  sleep 20   # de run truoc cap phat xong bo nho
  bash -c "$cmd" > "$OUT/_stdout/probe__$name.log" 2>&1 &
  PID_OF[$slot]=$!; i=$((i+1))
done
wait
[[ -n "${DRY:-}" ]] && exit 0
nok=$(ls "$OUT/$G"/*/seed42/summary.json 2>/dev/null | wc -l)
echo "[probe] ket thuc: $nok/${#JOBS[@]} run co summary.json"
(( nok < ${#JOBS[@]} )) && echo "[probe] CO RUN LOI -> xem: grep -l Error $OUT/_stdout/probe__*.log"
echo "Dong goi:  tar czf probe_ef.tgz $OUT/$G $OUT/_stdout/probe__*.log"
