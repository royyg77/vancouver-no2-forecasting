"""Shared settings: paths, years, station IDs. No logic here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CLEAN = ROOT / "data" / "clean"

YEARS = list(range(2015, 2025))
PATTERN_YEARS = [2016, 2017, 2018, 2019, 2021, 2022] # training years only
PRE_COVID_YEARS = [2016, 2017, 2018, 2019]
VAL_YEAR = 2023
TEST_YEAR = 2024

CLARK = "E316370"
TSAWWASSEN = "E283549"
LOCAL_TZ = "America/Vancouver"

# Rain: one main gauge per target; blank hours are filled from the backup gauge
RAIN_FOR_TARGET = {CLARK: "harbour", TSAWWASSEN: "burns_bog"}
RAIN_BACKUP = "sea_island"

# Forecast times are local hours (America/Vancouver).
SCORE_ORIGIN_HOUR = 0 # only the midnight forecast is scored
TRAIN_ORIGIN_HOURS = [0, 6, 12, 18] # forecasts made at these hours are used for training
HORIZONS = list(range(1, 73)) # h = 1 to 72 hours ahead; h = 1 is the row labelled t0

# Graph model (GNN). Window and cut-off are fixed; the rest are starting values, tuned on 2023 (val) only.
GRAPH = PROCESSED / "graph"
GNN_WINDOW_HOURS = 48 # input rows t0 - 48h ... t0 - 1h
GNN_CUTOFF_KM = 25.0 # stations further apart than this are not linked
GNN_CALM_KMH = 3.6 # distance-only part of each edge weight (1 m/s), so calm hours still link neighbours
GNN_USE_O3 = True # each station's own ozone and its mask as inputs; set False for the run without ozone
GNN_HIDDEN = 32
GNN_LR = 1e-3
GNN_BATCH = 64
GNN_MAX_EPOCHS = 50
GNN_PATIENCE = 5 # epochs without a better 2023 loss before training stops
GNN_SEED = 0