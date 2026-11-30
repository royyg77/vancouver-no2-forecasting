"""Join forecast rows and features into one LightGBM table per target station, and save them."""

import pandas as pd

from pipeline import config, evaluate, features, forecasts


def build_station_table(
        target_id: str,
        grid: pd.DataFrame | None = None,
        stations: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
    """Build one station's LightGBM table in memory (nothing is saved). Leakage is checked in tests/test_leakage.py."""
    if grid is None:
        grid = pd.read_parquet(config.CLEAN / "clean_grid.parquet")
    if stations is None:
        stations = pd.read_parquet(config.CLEAN / "stations.parquet")
    qualifying_ids = features.get_qualifying_station_ids(stations)

    # 1. Build forecast schedule & past/calendar features
    f_rows = forecasts.build_forecast_rows(grid, target_id)
    past_feats = features.build_past_features(grid, target_id, qualifying_ids)
    cal_feats = features.build_calendar_features(f_rows["target_utc"])

    # 2. Join past features by issue_utc (t0) and calendar features by row index (target hour)
    table = f_rows.join(past_feats, on="issue_utc")
    table = pd.concat([table, cal_feats], axis=1)

    # 3. Baselines and the scored flag (only the midnight forecast, with y_true and persistence present)
    table["persistence"] = evaluate.persistence_baseline(table, grid, target_id)
    table["climatology"] = evaluate.climatology_baseline(table, grid, target_id)
    issue_hour = table["issue_utc"].dt.tz_convert(config.LOCAL_TZ).dt.hour
    table["scored"] = (
        (issue_hour == config.SCORE_ORIGIN_HOUR)
        & table["y_true"].notna()
        & table["persistence"].notna()
    )
    return table


def build_and_save_station(station_slug: str, target_id: str) -> None:
    table = build_station_table(target_id)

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