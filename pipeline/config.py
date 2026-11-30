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

# Forecast hour, scored rows, New Year rule and training hours go here once decided.
ISSUE_HOUR_LOCAL = 6          # Daily forecast at 06:00 local time (right before 7 AM rush)
HORIZONS = list(range(1, 73)) # Predict h = 1 to 72 hours ahead
NO_CROSS_YEAR_FORECASTS = True