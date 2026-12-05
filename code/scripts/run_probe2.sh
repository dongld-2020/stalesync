#!/usr/bin/env bash
# Probe 2 (sau probe EF): (a) tach dong gop cua trong so staleness/quality khi KB yeu (lambda = 0);
# (b) mep luoi FedBuff+top-K (K 2%, lr 0.3); (c) do nhay khi TINH thoi gian tai xuong (downlink = 4x uplink).
# 9 run, CIFAR-10 Dir 0.1, seed 42.  Ket qua: runs/probe2_cifar10_a0.1/
#   WAIT=1 GPUS="0" JOBS_PER_GPU=1 nohup bash scripts/run_probe2.sh > probe2.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0}; JOBS_PER_GPU=${JOBS_PER_GPU:-1}; PY=${PY:-python}; OUT=${OUT:-runs}
G=probe2_cifar10_a0.1
P=configs/pilot
EF="compression.error_feedback=true"
L0="strategy.params.l_init=0.0;strategy.params.l_final=0.0;strategy.params.gamma=0.0"
DL="system.include_download_time=true;system.device_classes=[{name: fast, compute_mult: 1.0, bandwidth_mbps: 10.0, down_bandwidth_mbps: 40.0, share: 0.3}, {name: medium, compute_mult: 3.0, bandwidth_mbps: 5.0, down_bandwidth_mbps: 20.0, share: 0.5}, {name: slow, compute_mult: 10.0, bandwidth_mbps: 1.0, down_bandwidth_mbps: 4.0, share: 0.2}]"
# ten | config goc | cac override, cach nhau bang ';'
JOBS=(
 "sb_K10_l0_ef1_lr0.03|$P/stalebank/K10_lf0.8__lr0.03.yaml|$EF;$L0"
 "sb_K10_l0_qoff_ef1_lr0.03|$P/stalebank/K10_lf0.8__lr0.03.yaml|$EF;$L0;strategy.params.quality='off'"
 "fbtk_K2_ef1_lr0.1|$P/fedbuff_topk/K10_ef1__lr0.1.yaml|compression.topk=0.02"
 "fbtk_K5_ef1_lr0.3|$P/fedbuff_topk/K10_ef1__lr0.1.yaml|compression.topk=0.05;client.lr=0.3"
 "dl_fbtk_K5_ef1_lr0.1|$P/fedbuff_topk/K10_ef1__lr0.1.yaml|compression.topk=0.05;$DL"
 "dl_sb_K5_l0.5_ef1_lr0.03|$P/stalebank/K10_lf0.8__lr0.03.yaml|$EF;compression.topk=0.05;strategy.params.l_final=0.5;$DL"
 "dl_fedbuff_lr0.03|$P/fedbuff/default__lr0.03.yaml|$DL"
 "dl_fedavgm_b0.9_lr0.01|$P/fedavgm/b0.9__lr0.01.yaml|$DL"
 "dl_ca2fl_eta1_lr0.01|$P/ca2fl/eta1.0__lr0.01.yaml|$DL"
)
mkdir -p "$OUT/_stdout"
exec 9>"$OUT/.probe2.lock"
if ! flock -n 9; then echo "[probe2] da co mot ban dang chay -> thoat"; exit 1; fi
NEED_MIB=${NEED_MIB:-6000}
gpu_ok() {
  command -v nvidia-smi >/dev/null || return 0
  for g in $GPUS; do
    free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    (( free >= NEED_MIB * JOBS_PER_GPU )) || { echo "[probe2] $(date +%H:%M) GPU $g con ${free} MiB, can ~$((NEED_MIB*JOBS_PER_GPU)) MiB"; return 1; }
  done
}
if [[ -z "${DRY:-}" ]]; then
  until gpu_ok; do
    [[ -n "${WAIT:-}" ]] || { echo "[probe2] dung (dat WAIT=1 de tu cho GPU ranh)"; exit 1; }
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
  CUDA_VISIBLE_DEVICES=$gpu $PY run_experiment.py "${args[@]}" > "$OUT/_stdout/probe2__$name.log" 2>&1 &
  PID_OF[$slot]=$!; i=$((i+1)); sleep 20
done
wait
[[ -n "${DRY:-}" ]] && exit 0
nok=$(ls "$OUT/$G"/*/seed42/summary.json 2>/dev/null | wc -l)
echo "[probe2] ket thuc: $nok/${#JOBS[@]} run co summary.json"
(( nok < ${#JOBS[@]} )) && echo "[probe2] CO RUN LOI -> xem: grep -l Error $OUT/_stdout/probe2__*.log"
echo "Dong goi:  tar czf probe2.tgz $OUT/$G $OUT/_stdout/probe2__*.log"
