"""Calendar, own-station NO2, weather and neighbour features, using only data known at forecast time.

Time rule: a grid row labelled s is known only at s + 1h, so a forecast made at t0
may use rows labelled <= t0 - 1h. ECCC weather rows were relabelled one hour back,
so row t0 - 1h is the reading taken at t0.

Column prefixes: own_ (own NO2), wx_ (YVR weather and rain), cal_ (calendar),
nb_ (other stations' NO2), o3_ (O3 at every qualifying station, the target's own included).
"""

import holidays
import numpy as np
import pandas as pd

from pipeline import config


def get_qualifying_station_ids(stations: pd.DataFrame) -> list[str]:
    """Return the 27 air-quality station IDs that passed the 2016-2019 coverage rule."""
    mask = (stations["kind"] == "air") & stations["passes_rule"].fillna(False)
    return sorted(stations.loc[mask, "station_id"].tolist())


def wind_components(speed_ms: pd.Series, dir_deg: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Wind (u, v) in m/s from speed and the direction the wind blows FROM (degrees).

    Calm hours (speed 0, no direction) get u = v = 0. Hours with no speed, or with
    speed but no direction, stay blank.
    """
    rad = np.radians(dir_deg)
    calm = speed_ms == 0
    u = (-speed_ms * np.sin(rad)).mask(calm, 0.0)
    v = (-speed_ms * np.cos(rad)).mask(calm, 0.0)
    return u, v


def rain_series(known: pd.DataFrame, target_id: str) -> tuple[pd.Series, pd.Series]:
    """The target's rain in mm per hour, and a filled flag (1 = the value came from the backup gauge).

    Blank only where both the main and the backup gauge are blank.
    """
    main = known[f"rain_{config.RAIN_FOR_TARGET[target_id]}_mm"]
    backup = known[f"rain_{config.RAIN_BACKUP}_mm"]
    filled = (main.isna() & backup.notna()).astype("float32")
    return main.fillna(backup), filled


def build_past_features(
        grid: pd.DataFrame,
        target_id: str,
        qualifying_ids: list[str],
    ) -> pd.DataFrame:
    """Compute past-only features indexed by issue_utc (t0), from grid rows labelled <= t0 - 1h."""
    # Shift the whole grid down one row: row t0 of `known` holds grid row t0 - 1h,
    # the newest row that is complete at t0. Every feature below is built from `known`.
    known = grid.shift(1)
    feats = pd.DataFrame(index=grid.index)
    y = known[f"no2_{target_id}"]

    # Own-station NO2: lag k is grid row t0 - k h (known.shift(k - 1))
    for lag in [1, 2, 3, 24, 48, 168]:
        feats[f"own_no2_lag_{lag}h"] = y.shift(lag - 1)

    # Trailing rolling stats over the windows ending at row t0 - 1h
    for win in [6, 24]:
        feats[f"own_no2_roll_mean_{win}h"] = y.rolling(win, min_periods=max(2, win // 2)).mean()
        feats[f"own_no2_roll_std_{win}h"] = y.rolling(win, min_periods=max(2, win // 2)).std()

    # Other qualifying stations' NO2 (the target is skipped: its NO2 is already in own_),
    # and O3 at every qualifying station, at row t0 - 1h
    for sid in qualifying_ids:
        if sid != target_id and f"no2_{sid}" in known.columns:
            feats[f"nb_no2_{sid}"] = known[f"no2_{sid}"]
        if f"o3_{sid}" in known.columns:
            feats[f"o3_{sid}_last"] = known[f"o3_{sid}"]

    # YVR weather (wx_): last reading (row t0 - 1h) and the 6 h mean ending there
    wx = {col: known[col] for col in ["yvr_temp_c", "yvr_rh_pct", "yvr_pressure_kpa", "yvr_wind_speed_ms"]}
    wx["yvr_wind_u"], wx["yvr_wind_v"] = wind_components(known["yvr_wind_speed_ms"], known["yvr_wind_dir_deg"])
    for col, series in wx.items():
        feats[f"wx_{col}_last"] = series
        feats[f"wx_{col}_mean_6h"] = series.rolling(6, min_periods=2).mean()

    # Rain: the target's main gauge, filled from the backup gauge where blank
    rain, filled = rain_series(known, target_id)
    feats["wx_rain_mm_24h"] = rain.rolling(24, min_periods=12).sum() # blank if fewer than half the hours have a value
    # Label of the newest row with rain > 0 (row r of `known` is grid row r - 1h); blanks and dry hours are skipped
    last_rain = pd.Series(known.index - pd.Timedelta(hours=1), index=known.index).where(rain > 0).ffill()
    feats["wx_rain_hours_since"] = (known.index - last_rain) / pd.Timedelta(hours=1) # 1 = it rained in row t0 - 1h
    feats["wx_rain_filled_24h"] = filled.rolling(24, min_periods=1).sum()

    return feats.astype("float32")


def build_calendar_features(target_utc: pd.Series) -> pd.DataFrame:
    """Compute deterministic calendar features for the target hour, in local Vancouver time."""
    local = target_utc.dt.tz_convert(config.LOCAL_TZ)
    hour = local.dt.hour
    month = local.dt.month
    dow = local.dt.day_of_week # 0 = Mon, 6 = Sun

    bc_hols = set(holidays.Canada(subdiv="BC", years=range(2015, 2026)).keys())
    is_holiday = pd.Series(local.dt.date, index=target_utc.index).isin(bc_hols)
    is_weekend = (dow >= 5) | is_holiday

    return pd.DataFrame({
        "cal_local_hour": hour.astype("int8"),
        "cal_day_of_week": dow.astype("int8"),
        "cal_is_holiday": is_holiday.astype("int8"),
        "cal_is_weekend_or_holiday": is_weekend.astype("int8"),
        "cal_hour_sin": np.sin(2 * np.pi * hour / 24.0).astype("float32"),
        "cal_hour_cos": np.cos(2 * np.pi * hour / 24.0).astype("float32"),
        "cal_month_sin": np.sin(2 * np.pi * (month - 1) / 12.0).astype("float32"),
        "cal_month_cos": np.cos(2 * np.pi * (month - 1) / 12.0).astype("float32"),
    }, index=target_utc.index)
