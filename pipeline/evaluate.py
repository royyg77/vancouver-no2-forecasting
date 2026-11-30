"""Persistence and hour-of-week baselines, and score(): RMSE, MAE, Bias and skill by day band."""

import numpy as np
import pandas as pd


def persistence_baseline(df: pd.DataFrame, grid: pd.DataFrame, target_id: str) -> np.ndarray:
    """Repeat the 24 observed hours ending at issue_utc across Days 1, 2, and 3."""
    # At 06:00 issue time: h=1 (07:00) repeats t0 - 23h; h=24 (06:00) repeats t0 - 0h
    lag_hours = 24 - ((df["h"] - 1) % 24) - 1
    source_utc = df["issue_utc"] - pd.to_timedelta(lag_hours, unit="h")
    return grid[f"no2_{target_id}"].reindex(source_utc).to_numpy(dtype="float32")


def climatology_baseline(train_df: pd.DataFrame, eval_df: pd.DataFrame) -> np.ndarray:
    """Predict the historical training mean for each (day_of_week, local_hour) pair."""
    lookup = (
        train_df.groupby(["day_of_week", "local_hour"])["y_true"]
        .mean()
        .rename("clim_pred")
    )
    merged = eval_df[["day_of_week", "local_hour"]].merge(
        lookup, on=["day_of_week", "local_hour"], how="left"
    )
    return merged["clim_pred"].to_numpy(dtype="float32")


def _compute_slice_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_pers: np.ndarray | None, mape_floor: float) -> dict:
    err = y_pred - y_true  # Positive = overprediction (Mean Bias Error)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err) / np.maximum(y_true, mape_floor)) * 100.0)
    bias = float(np.mean(err))

    res = {"n_hours": int(len(y_true)), "RMSE": rmse, "MAE": mae, "MAPE_%": mape, "Bias": bias}
    if y_pers is not None:
        pers_rmse = float(np.sqrt(np.mean((y_pers - y_true) ** 2)))
        res["Skill_Score"] = float(1.0 - (rmse / pers_rmse)) if pers_rmse > 0 else np.nan
    return res


def score(df: pd.DataFrame, y_pred: np.ndarray, y_pers: np.ndarray | None = None, mape_floor: float = 1.0) -> pd.DataFrame:
    """Evaluate predictions across Day 1/2/3, rush hours, and top 10% NO2 hours."""
    valid = ~np.isnan(df["y_true"].to_numpy()) & ~np.isnan(y_pred)
    if y_pers is not None:
        valid &= ~np.isnan(y_pers)

    sub = df.loc[valid]
    yt = sub["y_true"].to_numpy()
    yp = y_pred[valid]
    ypers = y_pers[valid] if y_pers is not None else None

    is_weekday = sub["is_weekend_or_holiday"].to_numpy() == 0
    hr = sub["local_hour"].to_numpy()
    p90 = np.nanpercentile(yt, 90)

    slices = {
        "Overall (1-72h)": np.ones(len(sub), dtype=bool),
        "Day 1 (1-24h)": sub["h"].between(1, 24).to_numpy(),
        "Day 2 (25-48h)": sub["h"].between(25, 48).to_numpy(),
        "Day 3 (49-72h)": sub["h"].between(49, 72).to_numpy(),
        "Weekday Rush (7-11a, 3-7p)": is_weekday & (((hr >= 7) & (hr <= 10)) | ((hr >= 15) & (hr <= 18))),
        f"Top 10% NO2 (>={p90:.1f} ppb)": yt >= p90,
    }

    rows = []
    for name, mask in slices.items():
        metrics = _compute_slice_metrics(yt[mask], yp[mask], ypers[mask] if ypers is not None else None, mape_floor)
        rows.append({"Slice": name, **metrics})

    return pd.DataFrame(rows).round(3)