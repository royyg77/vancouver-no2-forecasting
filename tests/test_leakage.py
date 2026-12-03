"""Features must not change when values at or after the forecast time are replaced.

For each forecast time t0, every grid value in rows >= t0 is replaced with junk;
the past features and persistence at t0 must stay the same.
A planted leak (a feature that reads row t0) must be caught, so the test is shown to work.

Left out on purpose: calendar features are a fixed function of the target hour, and
climatology is fitted on the training years. Neither reads the hours around t0.
"""

import numpy as np
import pandas as pd
import pytest

from pipeline import config, evaluate, features, forecasts

JUNK = 1e6
ISSUE_TIMES_LOCAL = [
    "2016-06-15 06:00",
    "2018-03-11 06:00", # inputs span the spring clock change (02:00 that day)
    "2020-04-10 12:00", # 2020, not in any split
    "2022-11-06 06:00", # inputs span the fall clock change (01:00 repeated)
    "2024-08-20 18:00",
]
TARGETS = [config.CLARK, config.TSAWWASSEN]


def to_utc(local: str) -> pd.Timestamp:
    return pd.Timestamp(local, tz=config.LOCAL_TZ).tz_convert("UTC")


@pytest.fixture(scope="module")
def grid() -> pd.DataFrame:
    return pd.read_parquet(config.CLEAN / "clean_grid.parquet")


@pytest.fixture(scope="module")
def qualifying_ids() -> list[str]:
    return features.get_qualifying_station_ids(pd.read_parquet(config.CLEAN / "stations.parquet"))


def junk_from(grid: pd.DataFrame, t0: pd.Timestamp) -> pd.DataFrame:
    """Copy of the grid with every value (blanks included) in rows >= t0 set to JUNK."""
    junked = grid.copy()
    junked.loc[junked.index >= t0] = JUNK
    return junked


def changed_columns(build, grid: pd.DataFrame, t0: pd.Timestamp) -> list[str]:
    """Feature columns whose value at t0 differs between the real and the junked grid (NaN equals NaN)."""
    before = build(grid).loc[t0]
    after = build(junk_from(grid, t0)).loc[t0]
    same = (before == after) | (before.isna() & after.isna())
    return before.index[~same].tolist()


@pytest.mark.parametrize("target_id", TARGETS)
@pytest.mark.parametrize("issue_local", ISSUE_TIMES_LOCAL)
def test_past_features_ignore_rows_from_t0_on(grid, qualifying_ids, target_id, issue_local):
    t0 = to_utc(issue_local)
    changed = changed_columns(lambda g: features.build_past_features(g, target_id, qualifying_ids), grid, t0)
    assert not changed, f"features that read rows >= t0: {changed}"


@pytest.mark.parametrize("issue_local", ISSUE_TIMES_LOCAL)
def test_persistence_uses_rows_before_t0(grid, issue_local):
    t0 = to_utc(issue_local)
    rows = forecasts.build_forecast_rows(grid, config.CLARK)
    rows = rows[rows["issue_utc"] == t0]
    assert len(rows) == len(config.HORIZONS)

    assert (evaluate.persistence_source_utc(rows) <= t0 - pd.Timedelta(hours=1)).all()
    before = evaluate.persistence_baseline(rows, grid, config.CLARK)
    after = evaluate.persistence_baseline(rows, junk_from(grid, t0), config.CLARK)
    assert np.array_equal(before, after, equal_nan=True)


def test_planted_leak_is_caught(grid, qualifying_ids):
    t0 = to_utc(ISSUE_TIMES_LOCAL[0])

    def leaky_build(g: pd.DataFrame) -> pd.DataFrame:
        feats = features.build_past_features(g, config.CLARK, qualifying_ids)
        feats["own_no2_leak"] = g[f"no2_{config.CLARK}"].astype("float32") # row t0 itself: not known until t0 + 1h
        return feats

    # The same comparison must flag the planted column, and only that one
    assert changed_columns(leaky_build, grid, t0) == ["own_no2_leak"]
