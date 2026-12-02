"""Persistence and hour-of-week (climatology) baselines, training-year stats, and score(): RMSE, MAE,
Bias, NMAE and skill by slice. Skill is reported against both baselines: "Skill" vs persistence and
"Skill_clim" vs climatology, each 1 - model RMSE / baseline RMSE on the same rows.
"""

import numpy as np
import pandas as pd

from pipeline import config


def persistence_baseline(df: pd.DataFrame, grid: pd.DataFrame, target_id: str) -> np.ndarray:
    """Persistence: for a target row t in day band d, the value at row t - 24*d hours.

    This repeats the last 24 known rows (t0 - 24h ... t0 - 1h) for days 1, 2 and 3.
    """
    return grid[f"no2_{target_id}"].reindex(persistence_source_utc(df)).to_numpy(dtype="float32")


def persistence_source_utc(df: pd.DataFrame) -> pd.Series:
    """The grid row persistence copies for each table row: target_utc - 24 * day_band hours."""
    return df["target_utc"] - pd.to_timedelta(24 * df["day_band"].astype("int64"), unit="h")


def climatology_baseline(df: pd.DataFrame, grid: pd.DataFrame, target_id: str) -> np.ndarray:
    """Hour-of-week mean NO2 of the target station, fitted on the training years only.

    The profile comes from the grid's hourly values (not y_true, whose hours repeat across
    horizons and forecast times), grouped by local day of week and hour, and is mapped onto
    each row by its target hour (cal_day_of_week, cal_local_hour).
    """
    y = grid[f"no2_{target_id}"]
    local = y.index.tz_convert(config.LOCAL_TZ)
    in_fit = local.year.isin(config.PATTERN_YEARS)
    profile = y[in_fit].groupby([local.day_of_week[in_fit], local.hour[in_fit]]).mean()
    keys = pd.MultiIndex.from_arrays([df["cal_day_of_week"], df["cal_local_hour"]])
    return profile.reindex(keys).to_numpy(dtype="float32")


def training_stats(grid: pd.DataFrame, target_id: str) -> dict:
    """Mean and 90th percentile of the target's hourly NO2 in the training years.

    Fitted on config.PATTERN_YEARS (local year) only, so the cut-offs don't depend on the scored data.
    """
    y = grid[f"no2_{target_id}"]
    y = y[y.index.tz_convert(config.LOCAL_TZ).year.isin(config.PATTERN_YEARS)].dropna()
    return {"mean": float(y.mean()), "p90": float(np.percentile(y, 90))}


def _compute_slice_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pers: np.ndarray,
        y_clim: np.ndarray,
        train_mean: float,
    ) -> dict:
    err = y_pred - y_true # positive = overprediction
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    pers_rmse = float(np.sqrt(np.mean((y_pers - y_true) ** 2)))
    clim_rmse = float(np.sqrt(np.mean((y_clim - y_true) ** 2)))
    return {
        "n_hours": int(len(y_true)),
        "RMSE": rmse,
        "MAE": mae,
        "Bias": float(np.mean(err)),
        "NMAE_%": 100.0 * mae / train_mean, # MAE as a share of the training-years mean NO2
        "Skill": 1.0 - rmse / pers_rmse if pers_rmse > 0 else np.nan, # skill vs persistence (RMSE)
        "Skill_clim": 1.0 - rmse / clim_rmse if clim_rmse > 0 else np.nan, # skill vs climatology (RMSE)
    }


def score(df: pd.DataFrame, y_pred: np.ndarray | pd.Series, stats: dict) -> pd.DataFrame:
    """Score predictions on the rows with df["scored"], by day band, weekday rush and top-10% hours.

    stats comes from training_stats(): its mean scales NMAE, and its p90 sets the top-10% cut-off.
    MAPE is reported only in the top-10% slice, where NO2 is far from zero.

    Two skill columns, both 1 - model RMSE / baseline RMSE on the slice's rows (NaN if the baseline
    RMSE is 0): "Skill" against df["persistence"] and "Skill_clim" against df["climatology"].
    Every scored row must have a climatology value, so all models are compared on the same hours.
    """
    y_pred = np.asarray(y_pred, dtype="float64")
    scored = df["scored"].to_numpy(dtype=bool)
    if np.isnan(y_pred[scored]).any():
        raise ValueError("a scored row has no prediction; every model must be scored on the same rows")
    if df.loc[scored, "climatology"].isna().any():
        raise ValueError("a scored row has no climatology value; every model must be compared with climatology on the same rows")

    sub = df.loc[scored]
    yt = sub["y_true"].to_numpy(dtype="float64")
    yp = y_pred[scored]
    ypers = sub["persistence"].to_numpy(dtype="float64")
    yclim = sub["climatology"].to_numpy(dtype="float64")

    is_weekday = sub["cal_is_weekend_or_holiday"].to_numpy() == 0
    hr = sub["cal_local_hour"].to_numpy()
    high = yt >= stats["p90"]

    slices = {
        "Overall (1-72h)": np.ones(len(sub), dtype=bool),
        "Day 1 (1-24h)": (sub["day_band"] == 1).to_numpy(),
        "Day 2 (25-48h)": (sub["day_band"] == 2).to_numpy(),
        "Day 3 (49-72h)": (sub["day_band"] == 3).to_numpy(),
        "Weekday Rush (7-11a, 3-7p)": is_weekday & (((hr >= 7) & (hr <= 10)) | ((hr >= 15) & (hr <= 18))),
        f"Top 10% NO2 (>={stats['p90']:.1f} ppb, training p90)": high,
    }

    rows = []
    for name, mask in slices.items():
        metrics = _compute_slice_metrics(yt[mask], yp[mask], ypers[mask], yclim[mask], stats["mean"])
        metrics["MAPE_high_%"] = float(np.mean(np.abs(yp[mask] - yt[mask]) / yt[mask]) * 100.0) if mask is high else np.nan
        rows.append({"Slice": name, **metrics})

    return pd.DataFrame(rows).round(3)
