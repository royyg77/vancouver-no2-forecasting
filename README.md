# Urban Mobility and Air Quality Forecasting (Group 7)

Shared code and notebooks for the COMP 9170 group project.

## Setup

1. Clone the repo and open a terminal in it.
2. Make a virtual environment with Python 3.12 and activate it:
   ```
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```
   On Windows, use `py -3.12 -m venv .venv` and then `.venv\Scripts\activate`.
3. Run `pip install -r requirements.txt`. For the graph model, use `requirements-gnn.txt` instead.
4. On a Mac, run `brew install libomp` once. LightGBM needs it.
5. Run `python download_data.py`. It downloads the raw data into `data/raw/` (61 files, about 770 MB, a few minutes).
6. Optional: run `notebooks/01_build_and_inspect.ipynb` with the `.venv` kernel to look at the raw data.

## Commands

| Command | What it does | Needs |
|---|---|---|
| `python download_data.py` | public sources -> `data/raw/` | internet |
| `python inspect_data.py <path>` or `--source <name> --year <yyyy>` | prints a summary of one `.csv` or `.parquet` file; changes nothing | the file |
| `python clean_data.py` | raw files -> cleaned hourly grid and station tables in `data/clean/`; the `data/clean/` files are already in git, so this is only needed after a cleaning change | the raw files |
| `python build.py` | cleaned grid -> one LightGBM table per target station, per split, in `data/processed/<station>/` | `data/clean/` |
| `python build.py graph` | cleaned grid -> graph model inputs, `data/processed/graph/graph_inputs.npz` | `data/clean/` |
| `pytest tests -q` | checks: no future values in the features, column names, graph inputs, graph model, `score()` (`tests/test_score.py`) | the built tables and graph inputs; the graph model tests need torch |
| `python run_all.py` | the full run: build, tests, then notebooks 02 and 03 (see "Full run" below) | `data/clean/`, `requirements-gnn.txt` |

`download_data.py` skips files that are already there. Options: `--only no2 weather`, `--years 2023-2024`, `--force`, `--list`. See `python download_data.py --help`.

## Splits

Years are local time (America/Vancouver).

| Split | Years | Used for |
|---|---|---|
| train | 2016–2019, 2021–2022 | fitting |
| val | 2023 | tuning, early stopping and comparing runs |
| test | 2024 | the final score, once, in the last section of each model notebook |

2015 is used only as look-back history for 2016's inputs. 2020 is not used. A forecast whose 72 hours would cross into another split is dropped.

## Notebooks

Run them with the `.venv` kernel, after `python build.py` (and `python build.py graph` for the graph model).

| Notebook | What it does |
|---|---|
| `01_build_and_inspect.ipynb` | a first look at the raw data |
| `02_lightgbm.ipynb` | LightGBM: tuned on 2023 (4 settings, early stopping), runs L1–L4, gain importance, costs; a final section scores 2024 once, at the end |
| `03_gnn.ipynb` | graph model: tuned on 2023 (4 settings), runs G1–G3; a final section scores 2024 once, at the end; needs `requirements-gnn.txt` |
| `04_figures.ipynb` | presentation figures from the saved results; run after the full run |

The runs:

| Run | Inputs |
|---|---|
| L1 | own NO2, YVR weather, calendar, the station's own ozone; no neighbours |
| L2 | L1 + the other stations' NO2 and ozone (the main LightGBM run) |
| L3 | L2 + rain |
| L4 | L2 without the calendar columns |
| G1 | graph model with no links between stations |
| G2 | links weighted by distance |
| G3 | links weighted by distance and wind |

`Proposal_EDA_Group7.ipynb` (the exploration from the proposal) is kept for reference and is not part of the final run.

## Results

Running the notebooks writes these files to `results/`.

| Notebook | Files |
|---|---|
| `02_lightgbm.ipynb` | `lightgbm_tuning.csv`, `lightgbm_val_scores.csv`, `lightgbm_val_runs.csv`, `lightgbm_val_predictions.parquet`; the final section adds `lightgbm_test_scores.csv` and `lightgbm_test_predictions.parquet` |
| `03_gnn.ipynb` | `gnn_tuning.csv`, `gnn_val_scores.csv`, `gnn_val_runs.csv`, `gnn_val_predictions.parquet`; the final section adds `gnn_test_scores.csv` and `gnn_test_predictions.parquet` |
| `04_figures.ipynb` | `figures/`: 9 slide figures (`fig1_station_map` to `fig9_coverage`), each as `.png` (200 dpi) and `.svg`; it only reads the files above |

Final scores on 2024 (test), all forecast hours (1–72 h ahead), from `lightgbm_test_scores.csv` and `gnn_test_scores.csv`:

| Model | Clark Drive RMSE (ppb) | Clark Drive Skill | Tsawwassen RMSE (ppb) | Tsawwassen Skill |
|---|---|---|---|---|
| LightGBM L2 | 6.323 | 0.273 | 4.386 | 0.308 |
| GNN G1 | 6.501 | 0.253 | 4.594 | 0.275 |
| GNN G3 | 6.641 | 0.237 | 4.633 | 0.269 |
| Persistence | 8.703 | 0.0 | 6.339 | 0.0 |
| Climatology | 8.573 | 0.015 | 5.096 | 0.196 |

- Skill = 1 − model RMSE ÷ persistence RMSE, on the same hours. 0 means no better than persistence.
- The other runs, the other slices and the 2023 (validation) scores are in the `*_test_scores.csv` and `*_val_scores.csv` files.
- Machine (from `run_info.txt`): Google Colab, Tesla T4 GPU, Intel Xeon CPU with 8 cores, Python 3.13, commit `5daf848`.

## Full run

`python run_all.py` redoes the whole project in one command, and stops at the first step that fails:

| Step | What it does |
|---|---|
| 1. Machine and versions | prints Python, OS, CPU, GPU and package versions, and saves them with the date and git commit to `results/run_info.txt` |
| 2. Build | `python build.py`, then `python build.py graph` |
| 3. Tests | `pytest tests -q` |
| 4. Notebooks | runs `02_lightgbm.ipynb`, then `03_gnn.ipynb`, in place, and saves them with their outputs; this includes their final sections, which score 2024 |
| 5. Summary | lists the files in `results/` with their sizes, and the time each step took |

It writes `results/run_info.txt` and every results file listed above.

On Google Colab (pick a GPU runtime first):
1. `!python --version` (must be 3.12 or newer, as `pyproject.toml` requires) and `!nvidia-smi`
2. `!git clone https://github.com/royyg77/vancouver-no2-forecasting.git`, then `%cd vancouver-no2-forecasting`
3. `!pip install -q -r requirements-gnn.txt` (pip may warn about Colab's preinstalled packages; that's harmless)
4. `!python run_all.py`
5. Before the session ends, bring the outputs back: `!zip -r final_run.zip results notebooks/02_lightgbm.ipynb notebooks/03_gnn.ipynb`, then download `final_run.zip` from Colab's Files panel and unzip it at the repo root, so the files land in `results/` and `notebooks/` (not one folder deeper).

`data/clean/` is in git, so no download is needed. `brew install libomp` is a Mac-only step; Colab doesn't need it.

## Column definitions

These are the columns of the model tables in `data/processed/<station>/`.

**Fixed columns:** `issue_utc`, `h`, `target_utc`, `day_band`, `split`, `y_true`, `persistence`, `climatology`, `scored`

`h` is a key and also a model input.

**Feature columns** start with one of these prefixes:

| Prefix | Features |
|---|---|
| `own_` | the station's own NO2 history (lags and rolling stats) |
| `wx_` | YVR weather (`wx_yvr_*`) and rain (`wx_rain_*`) |
| `cal_` | calendar |
| `nb_` | neighbouring stations' NO2 |
| `o3_` | ozone: the station's own (`o3_<id>_last`) and the other stations that measure it |

Select features by prefix, not by listing names.

## Working together

- Work on a branch. When it runs, merge it into `main` yourself.
- Before pushing `main`: pull, merge, rerun what you changed, then push. `main` should always run.
- One branch edits a notebook at a time. To experiment, copy it under a new name.
- If you change `pipeline/` or `config.py`, tell the group: everyone pulls and reruns `build.py`.
- Notebook outputs are kept in git.
- 2024 is scored once, in the last section of each model notebook. Nothing is chosen or tuned on 2024.
