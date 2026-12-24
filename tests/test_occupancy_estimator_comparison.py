import numpy as np
import pandas as pd
import pytest

from scripts.compare_occupancy_estimators import occupancy_features


def test_occupancy_uses_exact_clock_time_or_latest_valid_measurement():
    stamps = pd.to_datetime([
        "2017-07-25 00:10Z", "2017-07-25 00:20Z", "2017-07-26 00:00Z",
        "2017-07-26 00:10Z", "2017-07-26 00:20Z", "2017-07-26 00:30Z",
    ])
    history = pd.Series([0, np.nan, 40, np.nan, -5, 90], index=stamps)
    issues = stamps[[2, 3, 4]]
    result = occupancy_features(history, issues)
    assert result.E1_occupancy_prediction.tolist() == [0, 40, 40]
    assert result.E2_occupancy_prediction.tolist() == [40, 40, 40]
    assert result.E1_used_causal_fallback.tolist() == [False, True, True]
    assert result.E1_source_timestamp.tolist() == [stamps[0], stamps[2], stamps[2]]
    assert result.E2_source_timestamp.tolist() == [stamps[2]] * 3

    history.loc[stamps[5]] = 999
    pd.testing.assert_frame_equal(result, occupancy_features(history, issues))


def test_occupancy_with_no_available_observation_stays_missing():
    issues = pd.to_datetime(["2017-07-25 00:00Z"])
    history = pd.Series([1.0], index=issues + pd.Timedelta(minutes=10))
    result = occupancy_features(history, issues)
    assert result.drop(columns="E1_used_causal_fallback").isna().all().all()
    assert not result.E1_used_causal_fallback.any()
    empty = occupancy_features(history.iloc[:0], issues)
    pd.testing.assert_frame_equal(result, empty)


def test_occupancy_rejects_duplicate_observation_timestamps():
    times = pd.to_datetime(["2017-07-25 00:00Z", "2017-07-25 00:00Z"])
    with pytest.raises(ValueError, match="unique"):
        occupancy_features(pd.Series([1, 2], index=times), times[:1])
