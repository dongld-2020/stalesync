#!/usr/bin/env bash
# Probe 4: kiem tra do vung cua ket qua probe 3 truoc khi lam pilot moi. Co tinh thoi gian tai xuong.
# (a) them seed 84, 126 cho cap so sanh chinh (tai dense vs sync K_down 2%); (b) mep luoi K_down 1%, 0.5%;
# (c) uplink K 2% (dense vs sync); (d) lr 0.03.   10 run.  Ket qua: runs/probe4_cifar10_a0.1/
#   WAIT=1 GPUS="0" JOBS_PER_GPU=1 nohup bash scripts/run_probe4.sh > probe4.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0}; JOBS_PER_GPU=${JOBS_PER_GPU:-1}; PY=${PY:-python}; OUT=${OUT:-runs}
G=probe4_cifar10_a0.1
P=configs/pilot
DL="system.include_download_time=true;system.device_classes=[{name: fast, compute_mult: 1.0, bandwidth_mbps: 10.0, down_bandwidth_mbps: 40.0, share: 0.3}, {name: medium, compute_mult: 3.0, bandwidth_mbps: 5.0, down_bandwidth_mbps: 20.0, share: 0.5}, {name: slow, compute_mult: 10.0, bandwidth_mbps: 1.0, down_bandwidth_mbps: 4.0, share: 0.2}]"
# ten | config goc | cac override, cach nhau bang ';'
B="$P/fedbuff_topk/K10_ef1__lr0.1.yaml"
U5="compression.topk=0.05;$DL"
U2="compression.topk=0.02;$DL"
S2="compression.downlink={mode: sync, topk: 0.02}"
JOBS=(
 "dense_K5|$B|$U5;seed=84"
 "sync_Kd0.02_K5|$B|$U5;$S2;seed=84"
 "dense_K5|$B|$U5;seed=126"
 "sync_Kd0.02_K5|$B|$U5;$S2;seed=126"
 "sync_Kd0.01_K5|$B|$U5;compression.downlink={mode: sync, topk: 0.01}"
 "sync_Kd0.005_K5|$B|$U5;compression.downlink={mode: sync, topk: 0.005}"
 "dense_K2|$B|$U2"
 "sync_Kd0.02_K2|$B|$U2;$S2"
 "sync_Kd0.01_K2|$B|$U2;compression.downlink={mode: sync, topk: 0.01}"
 "sync_Kd0.02_K5_lr0.03|$B|$U5;$S2;client.lr=0.03"
)
mkdir -p "$OUT/_stdout"
exec 9>"$OUT/.probe4.lock"
if ! flock -n 9; then echo "[probe4] da co mot ban dang chay -> thoat"; exit 1; fi
NEED_MIB=${NEED_MIB:-6000}
gpu_ok() {
  command -v nvidia-smi >/dev/null || return 0
  for g in $GPUS; do
    free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    (( free >= NEED_MIB * JOBS_PER_GPU )) || { echo "[probe4] $(date +%H:%M) GPU $g con ${free} MiB, can ~$((NEED_MIB*JOBS_PER_GPU)) MiB"; return 1; }
  done
}
if [[ -z "${DRY:-}" ]]; then
  until gpu_ok; do
    [[ -n "${WAIT:-}" ]] || { echo "[probe4] dung (dat WAIT=1 de tu cho GPU ranh)"; exit 1; }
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
  CUDA_VISIBLE_DEVICES=$gpu $PY run_experiment.py "${args[@]}" > "$OUT/_stdout/probe4__${name}__$i.log" 2>&1 &
  PID_OF[$slot]=$!; i=$((i+1)); sleep 20
done
wait
[[ -n "${DRY:-}" ]] && exit 0
nok=$(ls "$OUT/$G"/*/seed*/summary.json 2>/dev/null | wc -l)
echo "[probe4] ket thuc: $nok/${#JOBS[@]} run co summary.json"
(( nok < ${#JOBS[@]} )) && echo "[probe4] CO RUN LOI -> xem: grep -l Error $OUT/_stdout/probe4__*.log"
echo "Dong goi:  tar czf probe4.tgz $OUT/$G $OUT/_stdout/probe4__*.log"
