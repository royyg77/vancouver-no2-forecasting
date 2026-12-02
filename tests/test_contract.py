"""Table columns match the column contract; 72 rows per forecast; no forecast crosses a split;
the graph model uses the same forecast times."""

import pandas as pd
import pytest

from pipeline import config, forecasts, graph, tables

FIXED_COLUMNS = {
    "issue_utc", "target_utc", "h", "day_band", "split",
    "y_true", "persistence", "climatology", "scored",
}
FEATURE_PREFIXES = ("own_", "wx_", "cal_", "nb_", "tr_", "o3_") # O3 has its own prefix; rain is in wx_


@pytest.fixture(scope="session")
def clark_table() -> pd.DataFrame:
    """Clark Drive table, built once in memory per test session (nothing is saved)."""
    return tables.build_station_table(config.CLARK)


def test_every_column_is_fixed_or_prefixed(clark_table):
    bad = [c for c in clark_table.columns if c not in FIXED_COLUMNS and not c.startswith(FEATURE_PREFIXES)]
    assert not bad, f"columns without a valid prefix: {bad}"


def test_every_forecast_has_72_rows(clark_table):
    counts = clark_table.groupby("issue_utc").size()
    assert (counts == len(config.HORIZONS)).all(), counts[counts != len(config.HORIZONS)].head()


def test_no_target_hour_falls_in_another_split(clark_table):
    # split comes from issue_utc, so check each row's target hour against it
    target_split = forecasts.assign_splits(clark_table["target_utc"])
    bad = clark_table[target_split != clark_table["split"]]
    assert bad.empty, bad[["issue_utc", "target_utc", "split"]].head()


def test_target_is_issue_plus_h_minus_1(clark_table):
    expected = clark_table["issue_utc"] + pd.to_timedelta(clark_table["h"] - 1, unit="h")
    assert (clark_table["target_utc"] == expected).all()


def test_graph_origins_match_lightgbm_forecasts(clark_table):
    """The graph model trains and is scored on exactly LightGBM's forecast times, per split."""
    grid = pd.read_parquet(config.CLEAN / "clean_grid.parquet")
    origins = graph.forecast_origins(grid)
    for split in graph.GNN_SPLITS:
        gnn = set(origins.loc[origins["split"] == split, "issue_utc"])
        lgbm = set(clark_table.loc[clark_table["split"] == split, "issue_utc"])
        assert gnn == lgbm, f"{split}: {len(gnn - lgbm)} only in the graph list, {len(lgbm - gnn)} only in LightGBM's"
    assert (grid.index[origins["position"]] == origins["issue_utc"]).all()
