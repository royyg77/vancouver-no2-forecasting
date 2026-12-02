"""Graph model building blocks: bearings, the gap-filling rule. Runs without torch."""

import numpy as np
import pandas as pd

from pipeline import config, graph


def test_station_due_east_has_bearing_1_0():
    lat = np.array([49.2, 49.2])
    lon = np.array([-123.1, -123.0]) # station 1 is due east of station 0
    b = graph.station_bearings(lat, lon)
    assert np.allclose(b[1, 0], [1.0, 0.0], atol=1e-6) # from 0 to 1: east
    assert np.allclose(b[0, 1], [-1.0, 0.0], atol=1e-6)


def test_bearing_j_to_i_is_minus_i_to_j():
    stations = pd.read_parquet(config.CLEAN / "stations.parquet").set_index("station_id")
    ids = sorted(stations.index[(stations["kind"] == "air") & stations["passes_rule"].fillna(False)])
    b = graph.station_bearings(stations.loc[ids, "lat"].to_numpy(), stations.loc[ids, "lon"].to_numpy())
    assert np.allclose(b, -b.transpose(1, 0, 2), atol=1e-6)
    off_diag = ~np.eye(len(ids), dtype=bool)
    assert np.allclose(np.linalg.norm(b[off_diag], axis=-1), 1.0, atol=1e-5)
    assert (b[~off_diag] == 0).all()


def test_fill_gaps_carries_3_hours_then_uses_profile():
    idx = pd.date_range("2018-01-01 08:00", periods=10, freq="h", tz="UTC") # Mon 00:00 local on
    z = np.array([[0.5], [np.nan], [np.nan], [np.nan], [np.nan], [np.nan], [2.0], [np.nan], [np.nan], [np.nan]], dtype="float32")
    profiles = np.arange(168, dtype="float32")[:, None] / 100 # slot s → s / 100
    filled = graph.fill_gaps(z, idx, profiles)
    slots = graph.hour_of_week_slot(idx)
    expected = [0.5, 0.5, 0.5, 0.5, slots[4] / 100, slots[5] / 100, 2.0, 2.0, 2.0, 2.0]
    assert np.allclose(filled[:, 0], expected)


def test_fill_gaps_with_no_earlier_reading_uses_profile():
    idx = pd.date_range("2018-01-01 08:00", periods=3, freq="h", tz="UTC")
    z = np.array([[np.nan], [np.nan], [1.0]], dtype="float32")
    profiles = np.full((168, 1), -0.25, dtype="float32")
    assert np.allclose(graph.fill_gaps(z, idx, profiles)[:, 0], [-0.25, -0.25, 1.0])
