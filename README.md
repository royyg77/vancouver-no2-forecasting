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
5. Run `python download_data.py`. It downloads the raw data into `data/raw/` (about 370 MB, a few minutes).
6. Optional: run `notebooks/01_build_and_inspect.ipynb` with the `.venv` kernel to look at the raw data.

## Commands

| Command | What it does | Needs | Status |
|---|---|---|---|
| `python download_data.py` | public sources -> `data/raw/` | internet | works |
| `python inspect_data.py <path>` or `--source <name> --year <yyyy>` | prints a summary of one `.csv` or `.parquet` file; changes nothing | the file | works |
| `python clean_data.py` | raw files -> cleaned hourly grid and station tables in `data/clean/` | the raw files | works (the `data/clean/` files are already in git, so this is only needed after a cleaning change) |
| `python build.py` | cleaned grid -> one LightGBM table per target station, per split, in `data/processed/<station>/` | `data/clean/` | works |
| `python build.py graph` | cleaned grid -> graph model inputs, `data/processed/graph/graph_inputs.npz` | `data/clean/` | works |
| `pytest tests -q` | checks: no future values in the features, column names, graph inputs, graph model, `score()` (`tests/test_score.py`) | the built tables and graph inputs; the graph model tests need torch | works |
| `python run_all.py` | the full run: build, tests, then notebooks 02 and 03 (see "Full run" below) | `data/clean/`, `requirements-gnn.txt` | works |

`download_data.py` skips files that are already there. Options: `--only no2 weather`, `--years 2023-2024`, `--force`, `--list`. See `python download_data.py --help`.

## Notebooks

Run them with the `.venv` kernel, after `python build.py` (and `python build.py graph` for the graph model).

| Notebook | What it does |
|---|---|
| `01_build_and_inspect.ipynb` | a first look at the raw data |
| `02_lightgbm.ipynb` | LightGBM: tuned on 2023 (4 settings, early stopping), runs L1–L4, gain importance, costs; a final section scores 2024 once, at the end |
| `03_gnn.ipynb` | graph model: tuned on 2023 (4 settings), runs G1–G3; a final section scores 2024 once, at the end; needs `requirements-gnn.txt` |

## Results

Running the notebooks writes these files to `results/`.

| Notebook | Files |
|---|---|
| `02_lightgbm.ipynb` | `lightgbm_tuning.csv`, `lightgbm_val_scores.csv`, `lightgbm_val_runs.csv`, `lightgbm_val_predictions.parquet`; the final section adds `lightgbm_test_scores.csv` and `lightgbm_test_predictions.parquet` |
| `03_gnn.ipynb` | `gnn_tuning.csv`, `gnn_val_scores.csv`, `gnn_val_runs.csv`, `gnn_val_predictions.parquet`; the final section adds `gnn_test_scores.csv` and `gnn_test_predictions.parquet` |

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
- No 2024 scores until the end.
