#!/usr/bin/env bash
# Probe 3 (huong moi: nen hai chieu). FedBuff + top-K 5% + EF tren uplink, CO tinh thoi gian tai xuong
# (downlink = 4x uplink), so sanh cac muc dong bo downlink "sync" (public model + stamp theo toa do).
# Doi chung (tai xuong dense) la run dl_fbtk_K5_ef1_lr0.1 cua probe 2.
# 6 run, CIFAR-10 Dir 0.1, seed 42.  Ket qua: runs/probe3_cifar10_a0.1/
#   WAIT=1 GPUS="0" JOBS_PER_GPU=1 nohup bash scripts/run_probe3.sh > probe3.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0}; JOBS_PER_GPU=${JOBS_PER_GPU:-1}; PY=${PY:-python}; OUT=${OUT:-runs}
G=probe3_cifar10_a0.1
P=configs/pilot
DL="system.include_download_time=true;system.device_classes=[{name: fast, compute_mult: 1.0, bandwidth_mbps: 10.0, down_bandwidth_mbps: 40.0, share: 0.3}, {name: medium, compute_mult: 3.0, bandwidth_mbps: 5.0, down_bandwidth_mbps: 20.0, share: 0.5}, {name: slow, compute_mult: 10.0, bandwidth_mbps: 1.0, down_bandwidth_mbps: 4.0, share: 0.2}]"
# ten | config goc | cac override, cach nhau bang ';'
B="$P/fedbuff_topk/K10_ef1__lr0.1.yaml"
JOBS=(
 "sync_lossless_K5|$B|compression.topk=0.05;$DL;compression.downlink={mode: sync, topk: 1.0}"
 "sync_Kd0.10_K5|$B|compression.topk=0.05;$DL;compression.downlink={mode: sync, topk: 0.1}"
 "sync_Kd0.05_K5|$B|compression.topk=0.05;$DL;compression.downlink={mode: sync, topk: 0.05}"
 "sync_Kd0.02_K5|$B|compression.topk=0.05;$DL;compression.downlink={mode: sync, topk: 0.02}"
 "sync_Kd0.05_K5_lr0.03|$B|compression.topk=0.05;client.lr=0.03;$DL;compression.downlink={mode: sync, topk: 0.05}"
 "sync_Kd0.05_K10|$B|$DL;compression.downlink={mode: sync, topk: 0.05}"
)
mkdir -p "$OUT/_stdout"
exec 9>"$OUT/.probe3.lock"
if ! flock -n 9; then echo "[probe3] da co mot ban dang chay -> thoat"; exit 1; fi
NEED_MIB=${NEED_MIB:-6000}
gpu_ok() {
  command -v nvidia-smi >/dev/null || return 0
  for g in $GPUS; do
    free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    (( free >= NEED_MIB * JOBS_PER_GPU )) || { echo "[probe3] $(date +%H:%M) GPU $g con ${free} MiB, can ~$((NEED_MIB*JOBS_PER_GPU)) MiB"; return 1; }
  done
}
if [[ -z "${DRY:-}" ]]; then
  until gpu_ok; do
    [[ -n "${WAIT:-}" ]] || { echo "[probe3] dung (dat WAIT=1 de tu cho GPU ranh)"; exit 1; }
    sleep 300
  done
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SLOTS=(); for g in $GPUS; do for ((i=0;i<JOBS_PER_GPU;i++)); do SLOTS+=("$g"); done; done
declare -A PID_OF; i=0
for j in "${JOBS[@]}"; do
  IFS='|' read -r name cfg extra <<<"$j"
  args=(--config "$cfg" --set "experiment.group=$G" --set "experiment.name=$name" --set run.log_steps=true
        --set compression.ef_offload=true --out-root "$OUT" --skip-existing --quiet)
  IFS=';' read -r -a kvs <<<"$extra"
  for kv in "${kvs[@]}"; do args+=(--set "$kv"); done
  slot=$((i % ${#SLOTS[@]})); gpu=${SLOTS[$slot]}
  if [[ -n "${DRY:-}" ]]; then printf '%q ' CUDA_VISIBLE_DEVICES=$gpu $PY run_experiment.py "${args[@]}"; echo; i=$((i+1)); continue; fi
  [[ -n "${PID_OF[$slot]:-}" ]] && wait "${PID_OF[$slot]}"
  if [[ -n "${WAIT:-}" ]]; then until gpu_ok; do sleep 300; done; fi
  CUDA_VISIBLE_DEVICES=$gpu $PY run_experiment.py "${args[@]}" > "$OUT/_stdout/probe3__$name.log" 2>&1 &
  PID_OF[$slot]=$!; i=$((i+1)); sleep 20
done
wait
[[ -n "${DRY:-}" ]] && exit 0
nok=$(ls "$OUT/$G"/*/seed42/summary.json 2>/dev/null | wc -l)
echo "[probe3] ket thuc: $nok/${#JOBS[@]} run co summary.json"
(( nok < ${#JOBS[@]} )) && echo "[probe3] CO RUN LOI -> xem: grep -l Error $OUT/_stdout/probe3__*.log"
echo "Dong goi:  tar czf probe3.tgz $OUT/$G $OUT/_stdout/probe3__*.log"
