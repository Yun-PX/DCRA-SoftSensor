# Dual-Clock Backprop-Free Residual Aggregation for Industrial Soft Sensing Under Verification Latency

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-EE4C2C)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

DCRA adapts frozen industrial soft sensors during delayed label verification through a bank of closed-form residual experts and two risk controls.

## Overview and highlights

![Delayed feedback can increase error and negative transfer](assets/motivation_paradox.png)

- Five closed-form residual experts adapt without backpropagation.
- The verification blind window supplies trajectory and leverage hazards for risk-aware aggregation.
- The recorded DCRA benchmark averaged 0.520 ms per step, including frozen GRU inference.
- The transfer study covers GRU, 1D-TCN, iTransformer, and LightGBM.

## Repository structure

```text
DCRA-SoftSensor/
├── configs/           # Tasks, DCRA settings, and comparator search spaces
├── dcra/              # Data, backbones, causal adapters, and evaluation
│   └── reproduction/ # Shared benchmark workers
├── scripts/           # Data, training, and paper experiment entry points
├── examples/          # Synthetic delayed-drift demo
├── tests/             # Causal protocol checks
└── assets/            # Motivation figure
```

## Installation

```bash
conda create -n softsensor python=3.10 pip -y
conda activate softsensor
pip install -r requirements.txt
```

The DCRA replay, tests, and demo run on CPU. The full experimental protocol uses an NVIDIA GPU for backbone training and the CUDA Graph timing comparison. The reproduction scripts default to GPU 0, and accept `--gpu-ids 0 1 2 3` for multiple available devices.

## Dataset preparation

| Public dataset | Tasks | Sensor / evaluation cadence | Verification delays |
| --- | --- | --- | --- |
| [UCI Gas Turbine](https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set) | NOX and CO | 1 h / 1 h | 1, 6, 12, 24, 48 |
| [OpenML 43311 Mining Flotation](https://www.openml.org/d/43311) | Silica concentrate | 20 s / 1 h | 1, 3, 6, 12 |
| [1-Year Tennessee Eastman Process](https://github.com/anasouzac/new_tep_datasets) | XMEAS(38), XMEAS(34) | 3 min / 15 min and 6 min | 1, 4, 8, 16, 32 |

```bash
python scripts/prepare_data.py --data-dir ./data
```

The 24 task–delay settings use chronological splits. Mining uses completed hourly groups and excludes the iron-concentrate assay from the model inputs. The delay clock retains missing hours. Tennessee Eastman tasks align to the chromatograph refresh rate and use STATUS transitions for post-switch evaluation. The drift profile counts 285 status intervals, including the initial interval. The downloader checks schemas and uses SHA-256 where a reference digest is available.

## Quick start

```bash
pytest tests/test_causal_protocol.py
python examples/quickstart_demo.py
```

The synthetic stream reports RMSE and MAE for Frozen, Delayed_RLS, and DCRA without downloading data. In the stream, the current prediction is scored before a same-clock verification is released. In Mining, verifications strictly overdue during missing observation hours are available before the next prediction.

## Reproducing paper and appendix results

```bash
python scripts/train_backbones.py
python scripts/run_sota.py
python scripts/run_ablation.py
python scripts/run_mechanism.py
python scripts/run_transfer.py
python scripts/run_robustness.py
python scripts/run_diagnostics.py
```

The commands train the frozen backbones, run the 12-method benchmark (RQ1), export ablations and the 64-point sensitivity sweep (RQ2 and Appendix C.1), export the TEP-34 and Gas NOX traces and dataset drift profiles (RQ3 and Appendix A.1), evaluate transfer (RQ4), and run the five-seed 5% and 10% noise experiments and latency comparisons (RQ5). The diagnostics command regenerates the matched intermediate comparisons for Appendix C.2. RQ1 runs any missing intermediate comparisons first because the benchmark reuses their reference measurements. The final summary includes the inputs for Friedman–Nemenyi and paired Wilcoxon tests, tail quantiles, and empirical tail curves.

Run `bash scripts/run_all.sh` for the complete experiment sequence. The data, checkpoints, and results default to `./data`, `./checkpoints`, and `./results`. Set `DCRA_DATA_DIR`, `DCRA_CHECKPOINTS_DIR`, or `DCRA_RESULTS_DIR` before invoking the scripts to use other locations. Timings depend on the hardware and execution mode.

The commands above generate metrics, traces, and analysis outputs for the paper and appendix.

## Main results summary

Recorded paper results average delays within each task and then weight tasks equally. RMSE and Worst-10% RMSE are percentages of the matched Frozen GRU. Worst-10% summarizes the highest-error 200-step windows. NTR is the percentage of such windows where a method exceeds the matched frozen predictor's RMSE, computed across all windows.

| Method | Norm. RMSE (%) | Norm. Worst-10% (%) | Avg. NTR (%) | Latency (ms/step) |
| --- | ---: | ---: | ---: | ---: |
| Frozen_GRU | 100.000 | 100.00 | 0.00 | 0.348 |
| Delayed_RLS | 76.408 | 77.57 | 15.61 | 0.247 |
| Delayed_JITL | 77.299 | 79.03 | 16.79 | 0.784 |
| ADAPT_Z_Online | 78.804 | 80.73 | 19.23 | 0.681 |
| SOLID_Tuned | 81.240 | 82.89 | 20.79 | 1.042 |
| TAFAS | 82.061 | 86.18 | 24.25 | 0.294 |
| Proceed | 118.698 | 110.92 | 65.84 | 0.189 |
| DCRA-Fixed | 74.457 | 75.91 | 11.03 | 0.547 |
| DCRA | 74.351 | 75.48 | 11.22 | 0.520 |

## Citation and license

```bibtex
@misc{anonymous-dcra,
  author = {Anonymous Authors},
  title = {Dual-Clock Backprop-Free Residual Aggregation for Industrial Soft Sensing Under Verification Latency},
  note = {Manuscript under anonymous review}
}
```

The code is released under the [MIT License](LICENSE).

