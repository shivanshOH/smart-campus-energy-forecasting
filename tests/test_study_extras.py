"""Uncertainty, robustness and explanation studies."""

import json

import numpy as np
import pandas as pd
import pytest
from test_study import partition

from campus_forecast import study
from campus_forecast import study_extras as extras


@pytest.fixture
def prepared(tmp_path):
    for index, split in enumerate(("train", "validation")):
        part, _ = partition(rows=300, building="acb", seed=index)
        study.save_partition(study.table_path(tmp_path, "acb", "1h", split), part)
    return tmp_path


def test_corruption_is_consistent_across_overlapping_windows():
    part, _ = partition(rows=300)
    damaged = extras.corrupt_history(part, ("occupancy",), seed=1, missing_percent=30)
    occupancy = damaged.history["occupancy"]
    # The same reading appears one lag later in the next window.
    np.testing.assert_array_equal(occupancy[1:, 1:], occupancy[:-1, :-1])
    assert (occupancy != part.history["occupancy"]).mean() == pytest.approx(0.3, abs=0.05)
    np.testing.assert_array_equal(damaged.future["E2"][:, 0], occupancy[:, 0])


def test_corruption_never_uses_later_readings_or_touches_other_inputs():
    part, series = partition(rows=300)
    damaged = extras.corrupt_history(part, ("occupancy",), seed=1, outage_hours=6)
    row, clean = damaged.history["occupancy"][-1], part.history["occupancy"][-1]
    readings = series["occupancy"].astype(np.float32)
    last = 299 + study.LOOKBACK - 1
    changed = np.flatnonzero(row != clean)
    assert 0 < len(changed) <= 36
    for lag in changed:
        # The held value may predate this window, but is never newer than the gap.
        assert row[lag] in readings[: last - lag]
    for name in ("energy", *study.WEATHER, *study.CALENDAR):
        np.testing.assert_array_equal(damaged.history[name], part.history[name])
    np.testing.assert_array_equal(damaged.future["F"], part.future["F"])
    np.testing.assert_array_equal(damaged.target, part.target)


def test_outage_reaches_the_scored_rows():
    part, _ = partition(rows=300)
    for seed in range(5):
        damaged = extras.corrupt_history(part, study.WEATHER, seed=seed, outage_hours=6)
        assert not np.array_equal(damaged.features("C"), part.features("C"))


def test_robustness_and_importance_run_and_resume(prepared):
    arguments = (str(prepared), "acb", "1h", "ridge", "E2", "validation", 1)
    for run, folder in (
        (extras.run_robustness, "robustness-validation"),
        (extras.run_importance, "importance-validation"),
    ):
        assert run(*arguments) == ["acb-1h-ridge-E2"]
        assert run(*arguments) == []
        saved = json.loads((prepared / folder / "acb-1h-ridge-E2.json").read_text())
        assert saved["clean_mae"] > 0
    assert set(saved["mae_increase_wh"]) == {"energy", "calendar", "weather", "occupancy"}


def test_inputs_absent_from_the_feature_set_have_no_effect(prepared):
    arguments = (str(prepared), "acb", "1h", "ridge", "C", "validation", 1)
    extras.run_robustness(*arguments)
    extras.run_importance(*arguments)
    robust = json.loads((prepared / "robustness-validation/acb-1h-ridge-C.json").read_text())
    ranked = json.loads((prepared / "importance-validation/acb-1h-ridge-C.json").read_text())
    assert robust["mae_change_percent"]["occupancy/noise-5"] == pytest.approx(0)
    assert robust["rows_affected_percent"]["occupancy/missing-30"] == 0
    assert ranked["mae_increase_wh"]["occupancy"] == pytest.approx(0)


def test_quantiles_are_ordered_and_calibrated_off_the_scored_rows(prepared):
    pytest.importorskip("lightgbm")
    extras.run_quantiles(str(prepared), "acb", "1h", ("C",), "validation", 1)
    folder = prepared / "quantiles-validation"
    with np.load(folder / "acb-1h-C.npz") as data:
        assert (np.diff(data["raw"], axis=0) >= 0).all()
        assert (data["lower"] <= data["raw"][0]).all() and (data["upper"] >= data["raw"][2]).all()
    saved = json.loads((folder / "acb-1h-C.json").read_text())
    assert saved["calibration_rows"] < 300


def test_alerts_need_three_consecutive_readings_outside_the_interval():
    issue = pd.date_range("2024-01-01", periods=12, freq="10min", tz="UTC").delete(8)
    target = np.array([5, 5, 0, 0, 5, 0, 0, 0, 0, 0, 5], dtype=float)
    alerts = extras.find_alerts(issue, target, np.full(11, 4.0), np.full(11, 6.0))
    # Two low readings are ignored; a time gap restarts the count.
    assert alerts == [
        {
            "start": "2024-01-01T00:50:00+00:00",
            "end": "2024-01-01T01:10:00+00:00",
            "readings": 3,
            "direction": "lower than expected",
        }
    ]
