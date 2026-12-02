"""score(): skill against persistence ("Skill") and against climatology ("Skill_clim").

Uses a small hand-made table, no data files.
"""

import numpy as np
import pandas as pd
import pytest

from pipeline import evaluate

STATS = {"mean": 20.0, "p90": 30.0}


@pytest.fixture
def table() -> pd.DataFrame:
    """12 rows over the three day bands; the last row is not scored and holds values that would change every metric."""
    return pd.DataFrame({
        "scored": [True] * 11 + [False],
        "y_true": [10.0, 22.0, 35.0, 18.0, 25.0, 40.0, 12.0, 31.0, 16.0, 28.0, 9.0, 500.0],
        "persistence": [14.0, 15.0, 30.0, 25.0, 20.0, 33.0, 18.0, 22.0, 10.0, 35.0, 15.0, 0.0],
        "climatology": [12.0, 20.0, 28.0, 21.0, 23.0, 30.0, 15.0, 26.0, 19.0, 24.0, 13.0, 0.0],
        "day_band": [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
        "cal_is_weekend_or_holiday": [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0],
        "cal_local_hour": [8, 16, 3, 9, 7, 18, 12, 22, 10, 15, 8, 8],
    })


@pytest.fixture
def pred() -> np.ndarray:
    return np.array([11.0, 21.0, 32.0, 20.0, 24.0, 36.0, 14.0, 29.0, 17.0, 26.0, 11.0, np.nan])


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def slice_masks(t: pd.DataFrame) -> dict:
    """The rows of each slice, written out by hand (scored rows only)."""
    s = t[t["scored"]]
    hr = s["cal_local_hour"]
    rush = (s["cal_is_weekend_or_holiday"] == 0) & (hr.between(7, 10) | hr.between(15, 18))
    return {
        "Overall": np.ones(len(s), dtype=bool),
        "Day 1": (s["day_band"] == 1).to_numpy(),
        "Day 2": (s["day_band"] == 2).to_numpy(),
        "Day 3": (s["day_band"] == 3).to_numpy(),
        "Rush": rush.to_numpy(),
        "Top 10%": (s["y_true"] >= STATS["p90"]).to_numpy(),
    }


def test_skill_columns_match_hand_computed_values(table, pred):
    out = evaluate.score(table, pred, STATS)
    cols = list(out.columns)
    assert cols.index("Skill_clim") == cols.index("Skill") + 1

    s = table[table["scored"]]
    yt, yp = s["y_true"].to_numpy(), pred[table["scored"].to_numpy()]
    for i, mask in enumerate(slice_masks(table).values()):
        model = rmse(yp[mask], yt[mask])
        expected_skill = 1 - model / rmse(s["persistence"].to_numpy()[mask], yt[mask])
        expected_clim = 1 - model / rmse(s["climatology"].to_numpy()[mask], yt[mask])
        assert out.loc[i, "Skill"] == pytest.approx(round(expected_skill, 3), abs=1e-9)
        assert out.loc[i, "Skill_clim"] == pytest.approx(round(expected_clim, 3), abs=1e-9)


def test_baseline_scored_against_itself_has_zero_skill(table):
    clim = evaluate.score(table, table["climatology"].to_numpy(), STATS)
    pers = evaluate.score(table, table["persistence"].to_numpy(), STATS)
    assert (clim["Skill_clim"] == 0).all()
    assert (pers["Skill"] == 0).all()


def test_zero_baseline_rmse_gives_nan(table, pred):
    t = table.copy()
    t["climatology"] = t["y_true"] # a perfect climatology has RMSE 0
    out = evaluate.score(t, pred, STATS)
    assert out["Skill_clim"].isna().all()
    assert out["Skill"].notna().all()


def test_scored_row_without_climatology_raises(table, pred):
    t = table.copy()
    t.loc[2, "climatology"] = np.nan
    with pytest.raises(ValueError, match="climatology"):
        evaluate.score(t, pred, STATS)


def test_unscored_row_without_climatology_is_fine(table, pred):
    t = table.copy()
    t.loc[11, "climatology"] = np.nan
    out = evaluate.score(t, pred, STATS)
    assert out["Skill_clim"].notna().all()
