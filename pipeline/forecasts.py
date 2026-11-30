"""Forecast rows: one row per (forecast time, hours ahead), with target and split labels."""

import numpy as np
import pandas as pd

from pipeline import config


def assign_splits(issue_utc: pd.Series) -> pd.Series:
    """Label each forecast issue timestamp by its dataset split."""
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
    """Create one row per (issue_utc, h=1..72) for 2016-2024, enforcing the New Year rule."""
    local_index = grid.index.tz_convert(config.LOCAL_TZ)
    # Start scoring in 2016 (2015 remains in grid for lag lookbacks)
    mask = (local_index.hour == config.ISSUE_HOUR_LOCAL) & (local_index.year >= 2016)
    issue_times = grid.index[mask]

    if config.NO_CROSS_YEAR_FORECASTS:
        # Exclude Dec 29-31 issue times whose 72h horizon crosses Jan 1 into another year split
        end_local = (issue_times + pd.Timedelta(hours=max(config.HORIZONS))).tz_convert(config.LOCAL_TZ)
        issue_times = issue_times[issue_times.tz_convert(config.LOCAL_TZ).year == end_local.year]

    horizons = np.array(config.HORIZONS, dtype="int16")
    df = pd.DataFrame({
        "issue_utc": np.repeat(issue_times.to_numpy(), len(horizons)),
        "h": np.tile(horizons, len(issue_times)),
    })
    df["issue_utc"] = pd.to_datetime(df["issue_utc"], utc=True)
    df["target_utc"] = df["issue_utc"] + pd.to_timedelta(df["h"], unit="h")
    df["split"] = assign_splits(df["issue_utc"])

    # Attach ground-truth NO2 at target_utc (missing values stay NaN so they are excluded from loss)
    target_col = f"no2_{target_id}"
    df["y_true"] = grid[target_col].reindex(df["target_utc"]).to_numpy(dtype="float32")
    return df