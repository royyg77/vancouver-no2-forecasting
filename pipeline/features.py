"""Calendar, own-station NO2, weather and neighbour features, using only data known at forecast time."""

import holidays
import numpy as np
import pandas as pd

from pipeline import config


def get_qualifying_station_ids(stations: pd.DataFrame) -> list[str]:
    """Return the 27 air-quality station IDs that passed the 2016-2019 coverage rule."""
    mask = (stations["kind"] == "air") & stations["passes_rule"].fillna(False)
    return sorted(stations.loc[mask, "station_id"].tolist())

def build_past_features(
        grid: pd.DataFrame, 
        target_id: str, 
        qualifying_ids: list[str],
        flags: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
    working_grid = grid.copy()

    """Compute strictly past-only features indexed by issue_utc (t0)."""
    feats = pd.DataFrame(index=grid.index)
    y = grid[f"no2_{target_id}"]

    # Own-station NO2 lags anchored at t0 or earlier
    for lag in [0, 1, 2, 24, 48, 168]:
        feats[f"own_no2_lag_{lag}h"] = y.shift(lag)

    # Trailing rolling stats ending at t0 (never looking ahead to t0 + 1)
    for win in [6, 24]:
        feats[f"own_no2_roll_mean_{win}h"] = y.rolling(win, min_periods=max(2, win // 2)).mean()
        feats[f"own_no2_roll_std_{win}h"] = y.rolling(win, min_periods=max(2, win // 2)).std()

    # All 27 qualifying stations' NO2 and O3 observed at t0 (excludes failed/retired stations)
    for sid in qualifying_ids:
        if f"no2_{sid}" in working_grid.columns:
            feats[f"no2_{sid}_t0"] = working_grid[f"no2_{sid}"]
        if f"o3_{sid}" in working_grid.columns:
            feats[f"o3_{sid}_t0"] = working_grid[f"o3_{sid}"]
            
    # YVR weather (including u, v wind vectors) & rain gauges at t0 + 6h trailing mean
    wx_cols = [
        "yvr_temp_c", "yvr_rh_pct", "yvr_pressure_kpa",
        "yvr_wind_speed_ms", "yvr_wind_u", "yvr_wind_v",
        "rain_harbour_mm", "rain_burns_bog_mm", "rain_sea_island_mm",
    ]
    for col in wx_cols:
        if col in grid.columns:
            feats[f"{col}_t0"] = grid[col]
            feats[f"{col}_mean_6h"] = grid[col].rolling(6, min_periods=2).mean()

    return feats.astype("float32")


def build_calendar_features(target_utc: pd.Series) -> pd.DataFrame:
    """Compute deterministic calendar features at target time t0 + h in local Vancouver time."""
    local = target_utc.dt.tz_convert(config.LOCAL_TZ)
    hour = local.dt.hour
    month = local.dt.month
    dow = local.dt.dayofweek  # 0=Mon, 6=Sun

    bc_hols = set(holidays.Canada(subdiv="BC", years=range(2015, 2026)).keys())
    is_holiday = pd.Series(local.dt.date, index=target_utc.index).isin(bc_hols)
    is_weekend = (dow >= 5) | is_holiday

    return pd.DataFrame({
        "local_hour": hour.astype("int8"),
        "day_of_week": dow.astype("int8"),
        "is_holiday": is_holiday.astype("int8"),
        "is_weekend_or_holiday": is_weekend.astype("int8"),
        "hour_sin": np.sin(2 * np.pi * hour / 24.0).astype("float32"),
        "hour_cos": np.cos(2 * np.pi * hour / 24.0).astype("float32"),
        "month_sin": np.sin(2 * np.pi * (month - 1) / 12.0).astype("float32"),
        "month_cos": np.cos(2 * np.pi * (month - 1) / 12.0).astype("float32"),
    }, index=target_utc.index)