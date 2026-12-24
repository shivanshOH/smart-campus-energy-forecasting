"""The fast window builders must reproduce the original row-by-row output exactly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import reference_builders as reference

from campus_forecast.models.occupancy import TreeOccupancyForecaster
from campus_forecast.pipeline.features import make_issue_table
from campus_forecast.schema import FeatureConfiguration
from campus_forecast.services import _occupancy_prediction_table


def damaged_frame(regular_frame: pd.DataFrame, rows: int = 170) -> pd.DataFrame:
    """Two short buildings with missing readings, a time gap and imputed occupancy."""
    frame = regular_frame.groupby("building_id").head(rows).reset_index(drop=True)
    rng = np.random.default_rng(3)
    frame["occupancy"] = rng.integers(0, 40, len(frame)).astype(float)
    frame["occupancy_observed"] = rng.random(len(frame)) > 0.02
    for column, fraction in (("energy_wh", 0.02), ("temperature_c", 0.01), ("occupancy", 0.01)):
        frame.loc[rng.random(len(frame)) < fraction, column] = np.nan
    frame.loc[60, "working_day"] = np.nan
    return frame.drop(index=[90, 91, rows + 40])


def assert_same(actual, expected):
    pd.testing.assert_frame_equal(actual.features, expected.features, check_exact=True)
    pd.testing.assert_frame_equal(actual.targets, expected.targets, check_exact=True)
    pd.testing.assert_frame_equal(actual.target_timestamps, expected.target_timestamps)
    pd.testing.assert_series_equal(actual.issue_timestamps, expected.issue_timestamps)
    pd.testing.assert_series_equal(actual.building_ids, expected.building_ids)


@pytest.mark.parametrize("horizon", [1, 4])
@pytest.mark.parametrize("configuration", list(FeatureConfiguration))
def test_issue_table_matches_reference(regular_frame, configuration, horizon):
    frame = damaged_frame(regular_frame)
    options = {"configuration": configuration, "lookback_steps": 6, "horizon_steps": horizon}
    if configuration == FeatureConfiguration.PREDICTED_OCCUPANCY:
        forecasts = reference._occupancy_prediction_table(
            frame, train_end=frame.timestamp.max(), horizon_steps=horizon, seasonal_steps=12
        )
        # Missing forecasts must remove exactly the affected issues.
        options["predicted_occupancy"] = forecasts.drop(index=forecasts.index[::37])
    expected = reference.make_issue_table(frame, **options)
    assert len(expected.features) > 20
    assert_same(make_issue_table(frame, **options), expected)


def test_issue_table_without_complete_windows_is_empty(regular_frame):
    table = make_issue_table(
        regular_frame.head(5),
        configuration=FeatureConfiguration.ENERGY_ONLY,
        lookback_steps=6,
    )
    assert table.features.empty and table.targets.empty


@pytest.mark.parametrize("horizon", [1, 3])
def test_tree_training_table_matches_reference(regular_frame, horizon):
    frame = damaged_frame(regular_frame)
    fast = TreeOccupancyForecaster(lookback_steps=6)._make_table(frame, horizon)
    slow = reference.TreeOccupancyForecaster(lookback_steps=6)._make_table(frame, horizon)
    for actual, expected in zip(fast, slow, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("include_training", [True, False])
def test_tree_occupancy_forecasts_match_reference(regular_frame, include_training):
    frame = damaged_frame(regular_frame, rows=110)
    options = {
        "train_end": frame.timestamp.sort_values().iloc[150],
        "horizon_steps": 2,
        "model_name": "tree",
        "lookback_steps": 6,
        "refit_interval_steps": 30,
        "include_training_issues": include_training,
    }
    expected = reference._occupancy_prediction_table(frame, **options)
    actual = _occupancy_prediction_table(frame, **options)
    keys = ["building_id", "issue_timestamp", "horizon_step"]
    pd.testing.assert_frame_equal(
        actual.sort_values(keys).reset_index(drop=True),
        expected.sort_values(keys).reset_index(drop=True),
        check_dtype=False,
        rtol=1e-12,
    )
