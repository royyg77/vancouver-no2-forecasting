"""Graph model inputs: per-station NO2 and O3 (scaled, gap-filled, with masks), per-hour weather
and calendar, station geometry, and the forecast origins. No torch here: the model is in gnn.py.

Station order is sorted features.get_qualifying_station_ids(); column i is always the same station.

Time rule (as in features.py): a grid row labelled s is known only at s + 1h. A forecast made at
t0 (grid row p) reads input rows p - W ... p - 1, and its targets are rows p ... p + 71.

Fitted parameters (scalers and hour-of-week profiles) come from the training years only
(config.PATTERN_YEARS, local year) and are passed into the functions that apply them.
"""

import warnings

import numpy as np
import pandas as pd

from pipeline import config, features, forecasts

CARRY_HOURS = 3 # blank hours 1-3 after a real reading carry it forward; later ones use the hour-of-week profile
WEATHER_COLS = ["yvr_temp_c", "yvr_rh_pct", "yvr_pressure_kpa"]
WEATHER_NAMES = ["wind_u", "wind_v", "temp_z", "rh_z", "pressure_z"]
CALENDAR_NAMES = ["cal_hour_sin", "cal_hour_cos", *[f"cal_dow_{d}" for d in range(7)], "cal_is_holiday", "cal_is_weekend_or_holiday"]
GNN_SPLITS = ["train", "val", "test"]
GRAPH_FILE = config.GRAPH / "graph_inputs.npz"


# ---------- station arrays and masks ----------

def station_arrays(grid: pd.DataFrame, station_ids: list[str]) -> dict:
    """NO2 and O3 in ppb (T, N), blanks left as NaN, and masks (1 = observed).

    A station with no O3 column (Langdale) gets an all-blank O3 column.
    """
    no2 = grid.reindex(columns=[f"no2_{sid}" for sid in station_ids]).to_numpy(dtype="float32")
    o3 = grid.reindex(columns=[f"o3_{sid}" for sid in station_ids]).to_numpy(dtype="float32")
    return {
        "no2_ppb": no2,
        "o3_ppb": o3,
        "no2_mask": (~np.isnan(no2)).astype("uint8"),
        "o3_mask": (~np.isnan(o3)).astype("uint8"),
    }


# ---------- training-year scaling ----------

def training_rows(index: pd.DatetimeIndex) -> np.ndarray:
    """True for grid rows whose local year is a training year."""
    return np.asarray(index.tz_convert(config.LOCAL_TZ).year.isin(config.PATTERN_YEARS))


def training_scalers(values: np.ndarray, index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std per column over observed training-year rows.

    A column with no training reading (Langdale O3) gets mean 0, std 1, so it scales to 0 instead of NaN.
    """
    fit = np.asarray(values, dtype="float64")[training_rows(index)]
    observed = (~np.isnan(fit)).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning) # all-blank columns are handled below
        mean = np.nanmean(fit, axis=0)
        std = np.nanstd(fit, axis=0)
    mean = np.where(observed > 0, mean, 0.0)
    std = np.where((observed > 1) & (std > 0), std, 1.0)
    return mean.astype("float32"), std.astype("float32")


def zscore(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((values - mean) / std).astype("float32")


# ---------- gap filling ----------

def hour_of_week_slot(index: pd.DatetimeIndex) -> np.ndarray:
    """Local weekday * 24 + local hour, 0 (Mon 00:00) to 167 (Sun 23:00)."""
    local = index.tz_convert(config.LOCAL_TZ)
    return np.asarray(local.day_of_week * 24 + local.hour)


def hour_of_week_profiles(z_values: np.ndarray, index: pd.DatetimeIndex) -> np.ndarray:
    """Mean z-value per (local weekday, local hour) slot and station, over observed training-year hours → (168, N).

    A slot with no training reading (all of Langdale O3) is 0, the training mean after scaling.
    """
    fit = training_rows(index)
    df = pd.DataFrame(z_values[fit]).groupby(hour_of_week_slot(index)[fit]).mean()
    return df.reindex(range(168)).fillna(0.0).to_numpy(dtype="float32")


def fill_gaps(z_values: np.ndarray, index: pd.DatetimeIndex, profiles: np.ndarray) -> np.ndarray:
    """Fill every blank from the past only: carry the last real reading forward for blank hours 1-3
    after it; from blank hour 4 on, or with no earlier reading, use the profile value for that
    hour's weekday and hour. Observed values are left as they are.

    The count is from the start of the gap, so the fill at row r reads rows <= r only.
    """
    observed = ~np.isnan(z_values)
    pos = np.arange(len(z_values))[:, None]
    last = np.maximum.accumulate(np.where(observed, pos, -1), axis=0) # row of the latest real reading, -1 if none yet
    hours_since = pos - last
    carried = np.take_along_axis(z_values, np.maximum(last, 0), axis=0)
    carry = ~observed & (last >= 0) & (hours_since <= CARRY_HOURS)
    profile = profiles[hour_of_week_slot(index)] # (T, N)
    return np.where(observed, z_values, np.where(carry, carried, profile)).astype("float32")


# ---------- fitting and applying the parameters ----------

def fit_params(grid: pd.DataFrame, station_ids: list[str]) -> dict:
    """Scalers and hour-of-week profiles, fitted on the training years of this grid."""
    arrays = station_arrays(grid, station_ids)
    idx = grid.index
    params = {}
    for gas in ["no2", "o3"]:
        mean, std = training_scalers(arrays[f"{gas}_ppb"], idx)
        params[f"{gas}_mean"], params[f"{gas}_std"] = mean, std
        params[f"{gas}_profile"] = hour_of_week_profiles(zscore(arrays[f"{gas}_ppb"], mean, std), idx)
    params["weather_mean"], params["weather_std"] = training_scalers(grid[WEATHER_COLS].to_numpy(), idx)
    _, params["wind_std"] = training_scalers(raw_wind_uv(grid), idx) # wind is divided by its std only, so 0 stays calm
    return params


def raw_wind_uv(grid: pd.DataFrame) -> np.ndarray:
    """YVR wind (u, v) in m/s (T, 2), blank where features.wind_components leaves it blank."""
    u, v = features.wind_components(grid["yvr_wind_speed_ms"], grid["yvr_wind_dir_deg"])
    return np.column_stack([u.to_numpy(dtype="float32"), v.to_numpy(dtype="float32")])


def carry_forward(values: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Carry the last value forward over blanks; blanks before the first value get `start`."""
    filled = pd.DataFrame(values).ffill().to_numpy(dtype="float32")
    return np.where(np.isnan(filled), start, filled).astype("float32")


def weather_inputs(grid: pd.DataFrame, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-hour weather shared by all stations.

    Returns the model inputs (T, 5) in WEATHER_NAMES order (wind divided by its training std,
    temperature, humidity and pressure z-scored) and the filled wind in m/s (T, 2) for the edges.
    """
    wind_ms = carry_forward(raw_wind_uv(grid), np.zeros(2, dtype="float32"))
    wx_z = zscore(grid[WEATHER_COLS].to_numpy(dtype="float32"), params["weather_mean"], params["weather_std"])
    wx_z = carry_forward(wx_z, np.zeros(len(WEATHER_COLS), dtype="float32"))
    return np.column_stack([wind_ms / params["wind_std"], wx_z]).astype("float32"), wind_ms


def calendar_inputs(index: pd.DatetimeIndex) -> np.ndarray:
    """Calendar of every grid hour (T, 11) in CALENDAR_NAMES order, from features.build_calendar_features."""
    cal = features.build_calendar_features(pd.Series(index))
    dow = np.eye(7, dtype="float32")[cal["cal_day_of_week"].to_numpy()]
    return np.column_stack([
        cal["cal_hour_sin"], cal["cal_hour_cos"], dow,
        cal["cal_is_holiday"], cal["cal_is_weekend_or_holiday"],
    ]).astype("float32")


def node_inputs(grid: pd.DataFrame, station_ids: list[str], params: dict) -> dict:
    """Apply fitted parameters to a grid: filled z-scored NO2 and O3 with masks, weather, wind and calendar.

    Also returns the unfilled NO2 in ppb, the only source of targets.
    """
    arrays = station_arrays(grid, station_ids)
    idx = grid.index
    out = {"no2_ppb": arrays["no2_ppb"], "no2_mask": arrays["no2_mask"], "o3_mask": arrays["o3_mask"]}
    for gas in ["no2", "o3"]:
        z = zscore(arrays[f"{gas}_ppb"], params[f"{gas}_mean"], params[f"{gas}_std"])
        out[f"{gas}_z"] = fill_gaps(z, idx, params[f"{gas}_profile"])
    out["weather"], out["wind_uv_ms"] = weather_inputs(grid, params)
    out["calendar"] = calendar_inputs(idx)
    return out


def node_feature_names(use_o3: bool = config.GNN_USE_O3) -> list[str]:
    """Names of the per-station inputs, in cut_window's column order (20 with ozone, 18 without)."""
    o3 = ["o3_z", "o3_mask"] if use_o3 else []
    return ["no2_z", "no2_mask", *o3, *WEATHER_NAMES, *CALENDAR_NAMES]


def cut_window(inputs: dict, p: int, window: int, use_o3: bool = config.GNN_USE_O3) -> np.ndarray:
    """Node inputs for the forecast at grid row p: rows p - window ... p - 1 → (window, N, F),
    columns in node_feature_names(use_o3) order. Ozone is each station's own; Langdale has none, so its
    o3_z and o3_mask are 0.
    """
    if p - window < 0:
        raise ValueError(f"window of {window} rows does not fit before row {p}")
    rows = slice(p - window, p)
    gases = ["no2", "o3"] if use_o3 else ["no2"]
    own = [] # per-station columns, each (W, N, 1)
    for gas in gases:
        own.append(inputs[f"{gas}_z"][rows][..., None])
        own.append(inputs[f"{gas}_mask"][rows][..., None].astype("float32"))
    n = own[0].shape[1]
    shared = np.concatenate([inputs["weather"][rows], inputs["calendar"][rows]], axis=1) # (W, 16), same for every station
    return np.concatenate([
        *own,
        np.broadcast_to(shared[:, None, :], (window, n, shared.shape[1])),
    ], axis=2).astype("float32")


# ---------- geometry ----------

def station_bearings(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Unit vectors (east, north) from station j to station i at [i, j] → (N, N, 2); zero on the diagonal.

    Flat approximation over short distances: east = Δlon · cos(mean latitude), north = Δlat.
    """
    lat = np.asarray(lat, dtype="float64")
    lon = np.asarray(lon, dtype="float64")
    mean_lat = np.radians((lat[:, None] + lat[None, :]) / 2)
    east = (lon[:, None] - lon[None, :]) * np.cos(mean_lat)
    north = lat[:, None] - lat[None, :]
    vec = np.stack([east, north], axis=-1)
    length = np.linalg.norm(vec, axis=-1, keepdims=True)
    return np.divide(vec, length, out=np.zeros_like(vec), where=length > 0).astype("float32")


def neighbour_mask(dist_km: np.ndarray, cutoff_km: float = config.GNN_CUTOFF_KM) -> np.ndarray:
    """1 where j is another station within cutoff_km of i; a station may have no neighbours."""
    off_diag = ~np.eye(len(dist_km), dtype=bool)
    if (dist_km[off_diag] <= 0).any():
        raise ValueError("two different stations are 0 km apart")
    return (off_diag & (dist_km <= cutoff_km)).astype("uint8")


# ---------- forecast origins ----------

def forecast_origins(grid: pd.DataFrame, window: int = config.GNN_WINDOW_HOURS) -> pd.DataFrame:
    """One row per forecast (issue_utc, position = grid row of t0, split), train/val/test only.

    Taken from forecasts.build_forecast_rows, so the list is LightGBM's (origin hours and split-boundary
    drops included). The origins don't depend on the target station; Clark Drive is used to build them.
    """
    rows = forecasts.build_forecast_rows(grid, config.CLARK)
    origins = rows[["issue_utc", "split"]].drop_duplicates("issue_utc")
    origins = origins[origins["split"].isin(GNN_SPLITS)].reset_index(drop=True)
    origins["position"] = grid.index.get_indexer(origins["issue_utc"])
    last_target = origins["position"] + len(config.HORIZONS) - 1
    if (origins["position"] < window).any() or (last_target >= len(grid)).any() or (origins["position"] < 0).any():
        raise ValueError("an origin's input window or targets fall outside the grid")
    return origins[["issue_utc", "position", "split"]]


# ---------- build, save, load ----------

def build_graph_inputs(
        grid: pd.DataFrame | None = None,
        stations: pd.DataFrame | None = None,
        dist_df: pd.DataFrame | None = None,
    ) -> dict:
    """Everything the GNN needs, as numpy arrays (what save_graph_inputs writes)."""
    if grid is None:
        grid = pd.read_parquet(config.CLEAN / "clean_grid.parquet")
    if stations is None:
        stations = pd.read_parquet(config.CLEAN / "stations.parquet")
    if dist_df is None:
        dist_df = pd.read_parquet(config.CLEAN / "station_distances.parquet")

    station_ids = features.get_qualifying_station_ids(stations)
    meta = stations.set_index("station_id").loc[station_ids]
    params = fit_params(grid, station_ids)
    inputs = node_inputs(grid, station_ids, params)
    dist_km = dist_df.loc[station_ids, station_ids].to_numpy(dtype="float32")
    origins = forecast_origins(grid)

    return {
        "station_ids": np.array(station_ids),
        "timestamps_utc": grid.index.tz_convert("UTC").tz_localize(None).to_numpy(),
        **inputs,
        **params,
        "bearings": station_bearings(meta["lat"].to_numpy(), meta["lon"].to_numpy()),
        "dist_km": dist_km,
        "neighbours": neighbour_mask(dist_km),
        "origin_issue_utc": origins["issue_utc"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(),
        "origin_position": origins["position"].to_numpy(dtype="int64"),
        "origin_split": origins["split"].to_numpy(dtype=str),
        "node_feature_names": np.array(node_feature_names(config.GNN_USE_O3)), # for reference only; the model takes its inputs from node_feature_names()
        "calendar_names": np.array(CALENDAR_NAMES),
        "window_hours": np.array(config.GNN_WINDOW_HOURS),
        "cutoff_km": np.array(config.GNN_CUTOFF_KM),
    }


def save_graph_inputs(inputs: dict, path=GRAPH_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **inputs)


def load_graph_inputs(path=GRAPH_FILE) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def origins_frame(inputs: dict) -> pd.DataFrame:
    """The saved origins as a table, with issue_utc as a UTC timestamp (as in the LightGBM tables)."""
    return pd.DataFrame({
        "issue_utc": pd.to_datetime(inputs["origin_issue_utc"]).tz_localize("UTC"),
        "position": inputs["origin_position"],
        "split": inputs["origin_split"],
    })


def build_and_save() -> None:
    inputs = build_graph_inputs()
    save_graph_inputs(inputs)
    origins = origins_frame(inputs)
    print(f"  Saved {GRAPH_FILE.relative_to(config.ROOT)}")
    print(f"  Stations: {len(inputs['station_ids'])}, hours: {len(inputs['timestamps_utc']):,}")
    print("  Origins per split:", origins["split"].value_counts().to_dict())

