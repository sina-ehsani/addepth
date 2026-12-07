#!/bin/bash
# Precipitation window study, PredRNN (ST-LSTM) backbone (Dec 2): history windows of
# 12 h / 36 h (3 / 9 input steps of 8 half-hour frames), 4 h lead time, L = 6. The 24 h row is
# the existing 3-seed PredRNN runs (deeprerun / uni3 / uni2 / posrerun_7015), re-evaluated on this
# aligned test set by eval_precip_metrics.py --window 6 --align_window 9.
# Models: full depth (6), uniform 3, uniform 2, AdDepth (positional router, recency warm start
# [1,...,1,6], margin 3, lambda 0). 2 seeds each = 16 runs. Same recipe as the PredRNN
# precipitation runs (h64, constant lr 1e-3, val every 400 batches, patience 15, AMP).
# --align_window 9: every window (incl. the 24 h re-eval) predicts exactly the same test targets.
# Each run also writes MAE / CSI / SSIM ("extra") to its JSON. Jobs start one per idle GPU
# (no other process on it), longest first.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python}
C="--cell stlstm --align_window 9 --val_interval 400 --amp --gpu 0"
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
# Dec 2: the unclipped 36 h runs (labels pr_*_w9) were unstable (full depth stuck at the no-rain
# plateau, AdDepth spiking after ~2 epochs), so 36 h is re-run with --grad_clip 1.0 (labels pr_*_w9c).
for w in 9 3; do for m in addepth full uni3 uni2; do for s in 0 1; do JOBS+=("$m $w $s"); done; done; done
declare -A PID   # GPU -> pid of our job there (a GPU is only reused once that job has exited)
idle_gpu() {
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
  while IFS=', ' read -r i used; do
    [[ "$used" -lt 1000 && "${CLAIMED:-}" != *" $i "* ]] && { echo "$i"; return; }
  done; }
for job in "${JOBS[@]}"; do
  read -r m w s <<< "$job"
  label="pr_${m}_w${w}"; extra=""
  [ "$w" = 9 ] && { label="pr_${m}_w9c"; extra="--grad_clip 1.0"; }
  [ -f "logs/precip_${label}_s$s.log" ] && continue   # already started or done
  while :; do
    CLAIMED=" "; for g in "${!PID[@]}"; do kill -0 "${PID[$g]}" 2>/dev/null && CLAIMED+="$g "; done
    g=$(CLAIMED="$CLAIMED" idle_gpu); [ -n "$g" ] && break; sleep 300
  done
  echo "[$(date +%F\ %H:%M)] START $label s$s on GPU$g"
  CUDA_VISIBLE_DEVICES=$g nohup $PY -u bench_predrnn_precip.py $(args $m $w) $C $extra --label $label --seed $s \
    > logs/precip_${label}_s$s.log 2>&1 &
  PID[$g]=$!
done
wait
echo "=== PREDRNN WINDOW STUDY DONE $(date) ==="
# Dec 3: at 36 h with clipping, full depth s1 (stuck at the no-rain plateau, then stalled at val
# ~0.455) and AdDepth s1 (diverged after ~8 checks) failed; seed 2 was run in their place, by hand:
#   CUDA_VISIBLE_DEVICES=5 $PY -u bench_predrnn_precip.py --mode deep --layers 6 --window 9 $C --grad_clip 1.0 --label pr_full_w9c --seed 2
#   CUDA_VISIBLE_DEVICES=6 $PY -u bench_predrnn_precip.py $(args addepth 9) $C --grad_clip 1.0 --label pr_addepth_w9c --seed 2
