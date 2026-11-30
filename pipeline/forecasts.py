"""Forecast rows: one row per (forecast time, hours ahead), with target and split labels.

Time rule: a grid row labelled s covers s to s + 1h, so it is known only at s + 1h.
A forecast made at t0 may use rows labelled <= t0 - 1h, and h = 1 is the row labelled t0.
"""

import numpy as np
import pandas as pd

from pipeline import config


def assign_splits(issue_utc: pd.Series) -> pd.Series:
    """Label each timestamp by its dataset split, using its local date."""
    local = issue_utc.dt.tz_convert(config.LOCAL_TZ)
    year = local.dt.year
    md = local.dt.strftime("%m-%d")

    split = pd.Series("unused", index=issue_utc.index, dtype="object")
    split[year.isin(config.PATTERN_YEARS)] = "train"
    split[year == config.VAL_YEAR] = "val"
    split[year == config.TEST_YEAR] = "test"
    # Spring 2020 COVID-19 lockdown window (March 16 - May 31, 2020)
    split[(year == 2020) & (md >= "03-16") & (md <= "05-31")] = "lockdown_2020"
    return split


def build_forecast_rows(grid: pd.DataFrame, target_id: str) -> pd.DataFrame:
    """Create one row per (issue_utc, h = 1..72), from 2016 on, dropping forecasts that cross a split."""
    local_index = grid.index.tz_convert(config.LOCAL_TZ)
    # Forecasts start in 2016; 2015 stays in the grid for lag lookbacks
    mask = local_index.hour.isin(config.TRAIN_ORIGIN_HOURS) & (local_index.year >= 2016)
    issue_times = pd.Series(grid.index[mask])

    # A forecast belongs to the split of t0. Drop it if its last target row (t0 + 71h)
    # falls in another split. A year check alone would miss the mid-year lockdown edges.
    last_target = issue_times + pd.Timedelta(hours=max(config.HORIZONS) - 1)
    same_split = assign_splits(issue_times).to_numpy() == assign_splits(last_target).to_numpy()
    issue_times = issue_times[same_split]

    horizons = np.array(config.HORIZONS, dtype="int16")
    df = pd.DataFrame({
        "issue_utc": np.repeat(issue_times.to_numpy(), len(horizons)),
        "h": np.tile(horizons, len(issue_times)),
    })
    df["issue_utc"] = pd.to_datetime(df["issue_utc"], utc=True)
    df["target_utc"] = df["issue_utc"] + pd.to_timedelta(df["h"] - 1, unit="h") # h = 1 is the row labelled t0
    df["day_band"] = ((df["h"] - 1) // 24 + 1).astype("int8") # 1, 2, 3 for h 1-24, 25-48, 49-72
    df["split"] = assign_splits(df["issue_utc"])

    # Attach ground-truth NO2 at target_utc (missing values stay NaN so they are excluded from loss)
    target_col = f"no2_{target_id}"
    df["y_true"] = grid[target_col].reindex(df["target_utc"]).to_numpy(dtype="float32")
    return df
