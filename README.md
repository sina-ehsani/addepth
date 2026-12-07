# AdDepth: Learning Depth Schedules for Spatiotemporal Forecasting in One Training Run

Code and per-run results for the paper *Learning Depth Schedules for Spatiotemporal Forecasting
in One Training Run* (Sina Ehsani, Fenglian Pan, Jian Liu; submitted to *Neural Networks*).

AdDepth is a positional depth router trained jointly with a recurrent forecaster (PredRNN,
ConvLSTM). It learns a depth for each position in the input window with a straight-through
Gumbel-softmax estimator and deploys it as a fixed schedule, so the deployed model is an ordinary
fixed-depth network with no routing overhead.

## Layout
```
src/models/PredRNN.py        PredRNN with variable per-position depth (VarDepthPredRNN) and the
                             depth router (PredRNNRouted); --cell stlstm (PredRNN) or convlstm
src/models/DepthRouter.py    positional / input-conditioned depth router
src/extra_metrics.py         MAE, CSI@{0.5,2,5,10} mm/h and SSIM for precipitation
src/models/                  ConvLSTM-family models and depth routers
src/train_loop.py            training / evaluation loops
bench_predrnn.py             Moving MNIST 10->10 (5.1M / 20M / patchify) -- main entry point
bench_predrnn_precip.py      precipitation (IMERG crop); --window sets the history length,
                             --align_window makes different windows predict the same targets
eval_precip_metrics.py       re-scores trained precipitation checkpoints (MSE/MAE/CSI/SSIM) on an
                             aligned test set
bench_predrnn_taxi.py        NYC taxi
bench_predrnn_taxibj.py      TaxiBJ
bench_latency.py             wall-clock inference latency of trained checkpoints
run_*.sh, *_gpu*.sh          the exact launch commands used for the paper's runs
results/*.json               per-run metrics behind every table (test MSE, schedule, compute)
scripts/collect_paper_numbers.py  aggregates results/ into the paper's mean +- std (sample std)
scripts/collect_extra_metrics.py  aggregates MAE / CSI / SSIM from results/
precip_window_tables.json    precipitation history-window tables (12 / 24 / 36 h), with per-row
                             mean +- std, layer-step cost and learned schedules
figures/make_paper_figures.py     regenerates the paper figures from results/
test_*.py                    sanity checks for the variable-depth / routed models
                             (test_convlstm_window.py needs a trained precipitation checkpoint)
```

## ConvLSTM backbone (Appendix B)
`pilot_weather.py` (precipitation) and `pilot_mmnist.py` (Moving MNIST) train the short-horizon
ConvLSTM models of Appendix B. `run_convlstm_appendix.sh` lists the commands, and
`python scripts/collect_convlstm_appendix.py` rebuilds the table, the learned schedules and the
48 h / 72 h history runs from `results/pilot_*.json`.

## Environment
Python 3.10+, PyTorch 2.x (tested with 2.10 + CUDA 12.8), numpy, h5py, matplotlib.

## Data
Datasets are not included. Scripts expect them one level up (`../`), overridable by flags:
Moving MNIST (`../mnist_test_seq.npy`), precipitation (`../train_test_2015_2020.h5`, built with
`PreProcessing_Weather.ipynb` from NASA GPM IMERG), NYC taxi (`../all_tensors_7_zone2.h5`, from NYC
TLC trip records), TaxiBJ (`BJ{13..16}.h5`).

## Reproduce
```bash
# e.g. 20M Moving MNIST: full depth, hand-set ramp, router, and the uniform depth-3 control
python bench_predrnn.py --help
bash run_tuned_multiseed.sh          # launch scripts set GPUs in their headers
bash run_uniform3.sh
# precipitation history-window study (PredRNN, 12 / 24 / 36 h, aligned test targets)
bash run_precip_predrnn_windows.sh
bash run_precip_growbudget_w3.sh     # 12 h grow-from-shallow (no recency prior)
python eval_precip_metrics.py --window 6 --align_window 9 --labels deeprerun_7015:6 uni3_7015:3 uni2_7015:2 posrerun_7015:6 --seeds 0 1 2   # 24 h on the aligned test set
bash run_eval_extra.sh               # MAE / SSIM for the other datasets' checkpoints
# tables and figures from the per-run JSONs
python scripts/collect_paper_numbers.py
python figures/make_paper_figures.py
```
Set `PYTHON=/path/to/python` to choose the interpreter used by the launch scripts.

## Citation
If you use this code, please cite:
```bibtex
@article{ehsani2026addepth,
  title   = {Learning Depth Schedules for Spatiotemporal Forecasting in One Training Run},
  author  = {Ehsani, Sina and Pan, Fenglian and Liu, Jian},
  journal = {Submitted to Neural Networks},
  year    = {2026}
}
```

## License
MIT; see [LICENSE](LICENSE).
