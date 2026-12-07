#!/bin/bash
# Discovery without the recency prior, 12 h window (Dec 3): start every position at depth 1
# (margin 1) with compute budget lambda = 2e-4 -- the 24 h growbudget_lam2e-4 recipe -- on the
# aligned split of run_precip_predrnn_windows.sh. 2 seeds. Starts a run only when >= 2 GPUs are
# idle and takes the highest-numbered one (that queue takes the lowest), so the two never collide.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python}
A="--mode routed --cell stlstm --layers 6 --window 3 --align_window 9 --init_schedule 1 1 1 --init_margin 1.0
   --lambda_budget 2e-4 --val_interval 400 --amp --gpu 0 --label pr_growbudget_w3"
for s in 0 1; do
  [ -f "logs/precip_pr_growbudget_w3_s$s.log" ] && continue
  while :; do
    idle=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1000 {print $1}')
    [ $(echo "$idle" | grep -c .) -ge 2 ] && { g=$(echo "$idle" | tail -1); break; }
    sleep 240
  done
  echo "[$(date +%F\ %H:%M)] START pr_growbudget_w3 s$s on GPU$g"
  CUDA_VISIBLE_DEVICES=$g nohup $PY -u bench_predrnn_precip.py $A --seed $s > logs/precip_pr_growbudget_w3_s$s.log 2>&1 &
  sleep 300   # let it allocate before looking again
done
wait
