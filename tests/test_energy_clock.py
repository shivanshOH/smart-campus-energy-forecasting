import pandas as pd

from campus_forecast.data.clock import correct_power_clock


def seconds(*values):
    return [pd.Timestamp(v + "+05:30").timestamp() for v in values]


def test_only_the_faulty_interval_moves_and_unknown_times_are_dropped():
    recorded = seconds(
        "2016-08-01T09:00", "2017-07-07T23:59", "2017-07-08T00:00", "2017-07-09T23:59",
        "2017-07-10T00:00", "2017-08-01T03:30", "2017-10-28T23:59", "2017-10-29T00:00", "2024-01-01T00:00",
    )  # fmt: skip
    frame = pd.DataFrame({"timestamp": recorded, "power": range(9)})
    result = correct_power_clock(frame)
    assert result.timestamp.tolist() == seconds(
        "2016-08-01T09:00", "2017-07-07T23:59",
        "2017-07-10T04:30", "2017-08-01T08:00", "2017-10-29T04:29", "2024-01-01T00:00",
    )  # fmt: skip
    assert result.power.tolist() == [0, 1, 4, 5, 6, 8]
    assert result.timestamp.is_monotonic_increasing
    assert frame.timestamp.tolist() == recorded
