#!/bin/bash
# ConvLSTM backbone (paper Appendix B): short-horizon precipitation and Moving MNIST.
# Usage: bash run_convlstm_appendix.sh   (set PYTHON=... and CUDA_VISIBLE_DEVICES as needed)
# Results go to pilot_*.json; move them to results/ and run
#   python scripts/collect_convlstm_appendix.py
set -u
cd "$(dirname "$0")"
mkdir -p logs
PY=${PYTHON:-python}
W="--h5 ../train_test_2015_2020.h5 --key Precipitation --epochs 50 --patience 20 --num_workers 8 --amp"

# Precipitation, 24 h history (6 steps of 4 h), ConvLSTM with 6 layers.
# The original launch commands for full-depth seed 0 and the single uniform-depth-1 run were not
# kept; the lines below use the settings of the other precipitation runs.
for s in 0 1 2; do
  $PY -u pilot_weather.py $W --models deep --seed $s --tag _deep_s$s \
      --out pilot_w_seed_deep_s$s.json > logs/w_deep_s$s.log 2>&1
  $PY -u pilot_weather.py $W --models positional --lambda_budget 0 --seed $s --tag _pos_lam0_s$s \
      --out pilot_w_pos_lam0_s$s.json > logs/w_pos_lam0_s$s.log 2>&1
done
$PY -u pilot_weather.py $W --models shallow --seed 0 --tag _shallow \
    --out pilot_w_full_controls.json > logs/w_shallow.log 2>&1

# Longer histories (48 h and 72 h), one seed each, compute penalty 1e-3.
for win in 12 18; do
  $PY -u pilot_weather.py $W --models positional --window $win --lambda_budget 0.001 --seed 0 \
      --tag _pos_w${win}_s0 --out pilot_w_pos_w${win}_s0.json > logs/w_pos_w${win}.log 2>&1
done

# Moving MNIST (short horizon), three seeds; one JSON per seed holds every model.
for s in 0 1 2; do
  $PY -u pilot_mmnist.py --models positional deep shallow --seed $s \
      --epochs 50 --patience 20 --num_workers 8 --amp \
      --tag _s$s --out pilot_mm_s$s.json > logs/mmnist_s$s.log 2>&1
done
