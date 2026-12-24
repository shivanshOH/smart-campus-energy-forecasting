"""Correct a clock fault in the released I-BLEND building power table.

From the weekend of 8-9 July 2017 every meter's recorded time is 4.5 hours early:
weekday load profiles match the same season of 2016 only after adding about 270 minutes,
and occupancy stays on the correct clock. 4.5 hours is the difference between India and
UK summer time. The offset changes again when UK clocks change on 29 October 2017.
Evidence: docs/ENERGY_CLOCK_CORRECTION.md. Source files are never modified.
"""

from __future__ import annotations

import pandas as pd

CLOCK_PROTOCOL = "ist-clock-corrected-v1"
SHIFT = pd.Timedelta(minutes=270)
# Recorded (uncorrected) times. The exact changeover inside this weekend is unknown.
UNCERTAIN_FROM = pd.Timestamp("2017-07-08T00:00:00+05:30")
SHIFTED_FROM = pd.Timestamp("2017-07-10T00:00:00+05:30")
UNVERIFIED_FROM = pd.Timestamp("2017-10-29T00:00:00+05:30")
# The released energy data ends in 2017; other sources are not affected.
UNVERIFIED_UNTIL = pd.Timestamp("2018-01-02T00:00:00+05:30")


def correct_power_clock(frame: pd.DataFrame) -> pd.DataFrame:
    """Shift the faulty interval; drop readings whose true time is not established."""
    recorded = frame["timestamp"]
    uncertain = recorded.between(
        UNCERTAIN_FROM.timestamp(), SHIFTED_FROM.timestamp(), inclusive="left"
    )
    unverified = recorded.between(
        UNVERIFIED_FROM.timestamp(), UNVERIFIED_UNTIL.timestamp(), inclusive="left"
    )
    shifted = recorded.between(
        SHIFTED_FROM.timestamp(), UNVERIFIED_FROM.timestamp(), inclusive="left"
    )
    output = frame.copy()
    output["timestamp"] = recorded.where(~shifted, recorded + SHIFT.total_seconds())
    return output.loc[~(uncertain | unverified)].reset_index(drop=True)
