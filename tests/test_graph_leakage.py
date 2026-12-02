"""Graph model inputs must not change when values at or after the forecast time are replaced.

For each forecast time t0 (grid row p), every grid value in rows >= t0 is replaced with junk and the
node inputs are rebuilt with the scalers and profiles fitted on the untouched grid (they are fitted
parameters, like LightGBM's model). The input window (rows p - W ... p - 1) must stay the same.
A planted leak (a window that ends at row p itself) must be caught, so the test is shown to work.

Runs without torch: only pipeline.graph is imported.
"""

import numpy as np
import pandas as pd
import pytest

from pipeline import config, features, graph
from test_leakage import ISSUE_TIMES_LOCAL, junk_from, to_utc

WINDOW = config.GNN_WINDOW_HOURS


@pytest.fixture(scope="module")
def grid() -> pd.DataFrame:
    return pd.read_parquet(config.CLEAN / "clean_grid.parquet")


@pytest.fixture(scope="module")
def station_ids() -> list[str]:
    return features.get_qualifying_station_ids(pd.read_parquet(config.CLEAN / "stations.parquet"))


@pytest.fixture(scope="module")
def params(grid, station_ids) -> dict:
    return graph.fit_params(grid, station_ids)


@pytest.fixture(scope="module")
def real_inputs(grid, station_ids, params) -> dict:
    return graph.node_inputs(grid, station_ids, params)


@pytest.mark.parametrize("issue_local", ISSUE_TIMES_LOCAL)
def test_window_ignores_rows_from_t0_on(grid, station_ids, params, real_inputs, issue_local):
    t0 = to_utc(issue_local)
    p = grid.index.get_loc(t0)
    junk_inputs = graph.node_inputs(junk_from(grid, t0), station_ids, params)

    for use_o3 in [True, False]:
        before = graph.cut_window(real_inputs, p, WINDOW, use_o3)
        after = graph.cut_window(junk_inputs, p, WINDOW, use_o3)
        assert np.array_equal(before, after), f"the input window reads rows >= t0 (use_o3={use_o3})"

    # Edges use the raw wind of the same rows
    assert np.array_equal(real_inputs["wind_uv_ms"][p - WINDOW:p], junk_inputs["wind_uv_ms"][p - WINDOW:p])
    # Stronger: no input array changes anywhere before row p
    for key in ["no2_z", "no2_mask", "o3_z", "o3_mask", "weather", "wind_uv_ms", "calendar"]:
        assert np.array_equal(real_inputs[key][:p], junk_inputs[key][:p]), f"{key} changes before t0"


def test_planted_leak_is_caught(grid, station_ids, params, real_inputs):
    t0 = to_utc(ISSUE_TIMES_LOCAL[0])
    p = grid.index.get_loc(t0)
    junk_inputs = graph.node_inputs(junk_from(grid, t0), station_ids, params)

    # A window shifted by one row includes row t0, which is not known until t0 + 1h
    leaky_before = graph.cut_window(real_inputs, p + 1, WINDOW)
    leaky_after = graph.cut_window(junk_inputs, p + 1, WINDOW)
    assert not np.array_equal(leaky_before, leaky_after)


def test_window_rows(grid, station_ids, real_inputs):
    """The window's last row is the grid row labelled t0 - 1h."""
    t0 = to_utc(ISSUE_TIMES_LOCAL[0])
    p = grid.index.get_loc(t0)
    x = graph.cut_window(real_inputs, p, WINDOW)
    assert x.shape == (WINDOW, len(station_ids), len(graph.node_feature_names()))
    assert grid.index[p - 1] == t0 - pd.Timedelta(hours=1)
    assert np.array_equal(x[-1, :, 0], real_inputs["no2_z"][p - 1])


def test_window_with_ozone(station_ids, real_inputs):
    """With ozone: 20 inputs, columns 2 and 3 are the station's own o3_z and o3_mask for rows p - W ... p - 1."""
    p = 10_000
    x = graph.cut_window(real_inputs, p, WINDOW, use_o3=True)
    names = graph.node_feature_names(use_o3=True)
    assert len(names) == 20 and x.shape == (WINDOW, len(station_ids), len(names))
    assert names[2:4] == ["o3_z", "o3_mask"]
    assert np.array_equal(x[:, :, 2], real_inputs["o3_z"][p - WINDOW:p])
    assert np.array_equal(x[:, :, 3], real_inputs["o3_mask"][p - WINDOW:p].astype("float32"))


def test_window_without_ozone_is_the_18_column_window(station_ids, real_inputs):
    """Without ozone: NO2, its mask, weather and calendar only, built here column by column."""
    p = 10_000
    rows = slice(p - WINDOW, p)
    n = len(station_ids)
    shared = np.concatenate([real_inputs["weather"][rows], real_inputs["calendar"][rows]], axis=1)
    expected = np.concatenate([
        real_inputs["no2_z"][rows][..., None],
        real_inputs["no2_mask"][rows][..., None].astype("float32"),
        np.broadcast_to(shared[:, None, :], (WINDOW, n, shared.shape[1])),
    ], axis=2).astype("float32")
    x = graph.cut_window(real_inputs, p, WINDOW, use_o3=False)
    assert len(graph.node_feature_names(use_o3=False)) == 18 == x.shape[2]
    assert "o3_z" not in graph.node_feature_names(use_o3=False)
    assert x.dtype == expected.dtype and np.array_equal(x, expected)
