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
| `pytest tests -q` | checks: no future values in the features, column names, graph inputs, graph model | the built tables and graph inputs; the graph model tests need torch | works |

`download_data.py` skips files that are already there. Options: `--only no2 weather`, `--years 2023-2024`, `--force`, `--list`. See `python download_data.py --help`.

## Notebooks

Run them with the `.venv` kernel, after `python build.py` (and `python build.py graph` for the graph model).

| Notebook | What it does |
|---|---|
| `00_data_checks.ipynb` | checks on the cleaned grid: coverage, flagged hours, neighbours per station |
| `01_build_and_inspect.ipynb` | a first look at the raw data |
| `02_lightgbm.ipynb` | LightGBM per station, scored on 2023 |
| `03_lockdown.ipynb` | spring 2020 lockdown test (not started) |
| `04_gnn.ipynb` | graph model: train, loss curves, scores on 2023; needs `requirements-gnn.txt` |

## Column definitions

These are the column names every model table will use.

**Fixed columns:** `station`, `origin_utc`, `target_utc`, `h`, `day_band`, `split`, `y`, `persistence`, `climatology`, `scored`

`h` is a key and also a model input.

**Feature columns** start with one of these prefixes:

| Prefix | Features |
|---|---|
| `own_` | the station's own NO2 |
| `wx_` | weather |
| `cal_` | calendar |
| `nb_` | neighbouring stations |
| `tr_` | traffic, if it arrives |

Select features by prefix, not by listing names.

## Working together

- Work on a branch. When it runs, merge it into `main` yourself.
- Before pushing `main`: pull, merge, rerun what you changed, then push. `main` should always run.
- One branch edits a notebook at a time. To experiment, copy it under a new name.
- If you change `pipeline/` or `config.py`, tell the group: everyone pulls and reruns `build.py`.
- Notebook outputs are kept in git.
- No 2024 scores until the end.
