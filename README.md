# Forecasting through a sensor outage

DS4023 Machine Learning course project. This archive contains the group's experimental pipeline for ETTh1 and ETTh2, the frozen settings and the numeric reference tables. Each station is treated as a separate, univariate hourly oil-temperature forecasting problem (336 historical hours and a 96-hour forecast). We compare last-observed and seasonal baselines with DLinear and PatchTST under seven input conditions.

## Read the results

Open `reference_results/main_metrics.csv` to inspect the complete performance table. Each row identifies the station, method and missingness condition. MSE uses the training-standardized scale. MAE uses the original OT scale. `reference_results/tailaug_clean_paired_bootstrap.csv` gives the matched contrasts for DLinear tail augmentation and clean training. `reference_results/nonoverlap_metrics.csv` uses every fourth test origin. `reference_results/training_cost.csv` records the 24 original training runs.

## Obtain the data

Use the public [ETDataset release at the exact revision used in this project](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small). The study uses [ETTh1.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv) and [ETTh2.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh2.csv), 17,420 hourly rows per station. We use the date and OT columns. A copy of the upstream CC BY-ND 4.0 terms is in `data/LICENSE-ETT.txt`.

Extract the archive and open a terminal in the folder containing this README. Run the following command to download both original CSVs (~5 MB total) and verify their SHA-256 hashes. For offline use, place the two originals in `data/` first, then run the same command to verify them.

```sh
python code/prepare_data.py
```

## Set up the environment

Use a Python 3.11 virtual environment. The original runs used Python 3.11.13 and PyTorch 2.8.0 with CUDA 12.8 on an RTX 5090. Use the command below for a compatible NVIDIA machine. For CPU use, change the wheel index suffix from `cu128` to `cpu`. CPU timing and retrained weights can differ. The second command installs the packages used by the pipeline and plotting scripts.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-analysis.txt
```

## Reproduce the experiment

For a quick check that requires no model training, evaluate the most recent visible reading as a baseline for ETTh2. Its unaugmented historical inputs and the six missing-input conditions share the same 117 test origins.

```sh
python code/evaluate.py --station ETTh2 --model last --split test --frozen-config evidence/frozen_config.json --confirm-test-frozen --output-dir quick_check --device cpu
```

To build the whole frozen comparison, including all 24 learned runs, both baselines at each site and final analysis:

```sh
python reproduce.py --device cuda --output reproduction
```

An empty or new output directory is required. The command writes training checkpoints in `reproduction/runs/`, predictions and errors in `reproduction/evaluation/`, and tables and plots in `reproduction/analysis/`. The CPU alternative is `--device cpu`. The frozen configuration already contains the learning rates selected using clean validation data. The pilot results are recorded in `evidence/pilot-summary.json`; the full-run command starts with the selected settings. Reproducing the reference scores requires training the models. Original checkpoints and per-origin prediction archives are generated outputs and are omitted from this compact distribution.

## Code guide and attribution

| File or directory | Role |
| --- | --- |
| `code/experiment/protocol.py`, `code/experiment/data.py` | Chronological splits, paired missingness, causal filling, scaling and baseline rules |
| `code/train.py`, `code/training.py` | Augmentation, early stopping on clean validation data, checkpoint saving |
| `code/models.py`, `code/vendor/` | Model adapters, pinned DLinear and PatchTST implementations and their licenses |
| `code/evaluate.py` | Multi-step test predictions, MSE and MAE |
| `code/analyze_results.py` | Aggregation over origins and training seeds, paired block bootstrap, sensitivity checks and figures |
| `evidence/frozen_config.json`, `evidence/analysis-plan.json` | Prespecified settings, data and source fingerprints, paired comparison and aggregation |
| `qa/` | Historical numerical verification summaries for the original runs |
| `reproduce.py` | Runs the published training, evaluation and analysis entry points using the frozen settings |

DLinear comes from [LTSF-Linear](https://github.com/cure-lab/LTSF-Linear/tree/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6). PatchTST comes from [the supervised PatchTST implementation](https://github.com/yuqinie98/PatchTST/tree/204c21efe0b39603ad6e2ca640ef5896646ab1a9). The selected upstream files retain their Apache 2.0 licenses. Each license and the exact source paths are in `code/vendor/`. The group used AI assistance for study design, pipeline implementation, experimental execution, numerical analysis and preparation of written and presentation materials.
