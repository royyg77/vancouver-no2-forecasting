"""Join forecast rows and features into one LightGBM table per target station, and save them."""

import numpy as np
import pandas as pd

from pipeline import config, features, forecasts


def verify_no_leakage(table: pd.DataFrame, grid: pd.DataFrame, target_id: str) -> None:
    """Unit test confirming no future observations leak into past-only features."""
    assert (table["target_utc"] == table["issue_utc"] + pd.to_timedelta(table["h"], unit="h")).all()

    sample = table.sample(min(250, len(table)), random_state=42)
    raw_no2 = grid[f"no2_{target_id}"]

    # Verify lag_24h equals raw grid at issue_utc - 24h (never target_utc)
    expected_lag24 = raw_no2.reindex(sample["issue_utc"] - pd.Timedelta(hours=24)).to_numpy()
    assert np.allclose(sample["own_no2_lag_24h"].to_numpy(), expected_lag24, equal_nan=True), "Leakage in lag_24h!"

    # Verify y_true equals raw grid at target_utc
    expected_y = raw_no2.reindex(sample["target_utc"]).to_numpy()
    assert np.allclose(sample["y_true"].to_numpy(), expected_y, equal_nan=True), "Mismatch in y_true!"
    print(f"[PASS] Leakage check verified on {len(table):,} rows for {target_id}.")


def build_and_save_station(station_slug: str, target_id: str, mask_sensor_faults: bool = True) -> None:
    grid = pd.read_parquet(config.CLEAN / "clean_grid.parquet")
    stations = pd.read_parquet(config.CLEAN / "stations.parquet")
    flags = pd.read_parquet(config.CLEAN / "flags.parquet") if mask_sensor_faults else None
    qualifying_ids = features.get_qualifying_station_ids(stations)

    # 1. Build forecast schedule & past/calendar features
    f_rows = forecasts.build_forecast_rows(grid, target_id)
    past_feats = features.build_past_features(grid, target_id, qualifying_ids, flags=flags)
    cal_feats = features.build_calendar_features(f_rows["target_utc"])

    # 2. Join past features by issue_utc (t0) and calendar features by row index (t0 + h)
    table = f_rows.join(past_feats, on="issue_utc")
    table = pd.concat([table, cal_feats], axis=1)

    # 3. Verify zero leakage before saving
    verify_no_leakage(table, grid, target_id)

    out_dir = config.PROCESSED / station_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save main splits
    for split_name in ["train", "val", "test", "lockdown_2020"]:
        sub = table[table["split"] == split_name]
        sub.to_parquet(out_dir / f"{split_name}.parquet", compression="zstd", index=False)
        print(f"  Saved {station_slug}/{split_name}.parquet ({len(sub):,} rows)")

    # Save pre-COVID subset (2016-2019) for the Spring 2020 lockdown natural experiment
    pre_covid = table[table["issue_utc"].dt.tz_convert(config.LOCAL_TZ).dt.year.isin(config.PRE_COVID_YEARS)]
    pre_covid.to_parquet(out_dir / "pre_covid_train.parquet", compression="zstd", index=False)
    print(f"  Saved {station_slug}/pre_covid_train.parquet ({len(pre_covid):,} rows)")


def build_all() -> None:
    build_and_save_station("clark_drive", config.CLARK)
    build_and_save_station("tsawwassen", config.TSAWWASSEN)


if __name__ == "__main__":
    build_all()