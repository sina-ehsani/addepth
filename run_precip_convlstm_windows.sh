#!/bin/bash
# Precipitation window study with a stacked ConvLSTM backbone (Dec 1): history windows of
# 24 h / 48 h / 72 h (6 / 12 / 18 input steps of 8 half-hour frames), 4 h lead time, L = 6.
# Models: full depth (6), uniform 3, uniform 2, AdDepth (positional router, recency warm start
# [1,...,1,6], margin 3, lambda 0). 2 seeds each = 24 runs. Same recipe as the PredRNN
# precipitation runs (h64, constant lr 1e-3, val every 400 batches, patience 15, AMP).
# --align_window 18: every window predicts exactly the same train/val/test targets.
# Each run also writes MAE / CSI / SSIM ("extra") to its JSON. Jobs start one per idle GPU
# (no other process on it), longest first.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python}
C="--cell convlstm --align_window 18 --val_interval 400 --amp --gpu 0"
args() {   # model window -> bench args
  local m=$1 w=$2 init
  case $m in
    full)    echo "--mode deep --layers 6 --window $w" ;;
    uni3)    echo "--mode deep --layers 3 --window $w" ;;
    uni2)    echo "--mode deep --layers 2 --window $w" ;;
    addepth) init=$(printf '1 %.0s' $(seq 1 $((w - 1))))6
             echo "--mode routed --layers 6 --window $w --init_schedule $init --init_margin 3.0 --lambda_budget 0.0" ;;
  esac; }
JOBS=()
for w in 18 12 6; do for m in addepth full uni3 uni2; do for s in 0 1; do JOBS+=("$m $w $s"); done; done; done
declare -A PID   # GPU -> pid of our job there (a GPU is only reused once that job has exited)
idle_gpu() {
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
  while IFS=', ' read -r i used; do
    [[ "$used" -lt 1000 && "${CLAIMED:-}" != *" $i "* ]] && { echo "$i"; return; }
  done; }
for job in "${JOBS[@]}"; do
  read -r m w s <<< "$job"
  label="cl_${m}_w${w}"
  [ -f "logs/precip_${label}_s$s.log" ] && continue   # already started or done
  while :; do
    CLAIMED=" "; for g in "${!PID[@]}"; do kill -0 "${PID[$g]}" 2>/dev/null && CLAIMED+="$g "; done
    g=$(CLAIMED="$CLAIMED" idle_gpu); [ -n "$g" ] && break; sleep 300
  done
  echo "[$(date +%F\ %H:%M)] START $label s$s on GPU$g"
  CUDA_VISIBLE_DEVICES=$g nohup $PY -u bench_predrnn_precip.py $(args $m $w) $C --label $label --seed $s \
    > logs/precip_${label}_s$s.log 2>&1 &
  PID[$g]=$!
done
wait
echo "=== CONVLSTM WINDOW STUDY DONE $(date) ==="
