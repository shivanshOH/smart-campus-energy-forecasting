"""Dependent-sample summaries and paired day/block comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd

from campus_forecast.evaluation.metrics import block_bootstrap_ci, day_blocks


def seed_summary(values) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return {
        "runs": len(values),
        "mean": float(values.mean()) if len(values) else None,
        "median": float(np.median(values)) if len(values) else None,
        "standard_deviation": float(values.std(ddof=1)) if len(values) > 1 else None,
    }


def paired_block_comparison(
    actual, baseline, candidate, timestamps, *, block_days=1, seed=42, repetitions=1000
):
    """Paired MAE difference CI; negative values favor the candidate.

    All forecasts must refer to the same building, issues and target horizon.
    Resample entire contiguous blocks, retaining the pair within each draw.
    Multi-day blocks should be used as a dependence-sensitivity analysis.
    """
    y, b, c = [np.asarray(v, dtype=float).reshape(-1) for v in (actual, baseline, candidate)]
    t = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
    if not (len(y) == len(b) == len(c) == len(t)):
        raise ValueError("Paired comparison inputs must have equal length")
    if block_days < 1:
        raise ValueError("block_days must be positive")
    days = t.normalize().asi8 // pd.Timedelta(days=1).value
    blocks = (days - days.min()) // block_days
    delta = np.abs(y - c) - np.abs(y - b)
    return {
        "metric": "candidate_minus_baseline_mae",
        "block_days": block_days,
        **block_bootstrap_ci(
            delta,
            np.zeros_like(delta),
            statistic=lambda d, _: float(np.mean(d)),
            blocks=blocks,
            seed=seed,
            repetitions=repetitions,
        ),
    }


def forecast_confidence_intervals(frame: pd.DataFrame, *, seed=42, repetitions=1000) -> dict:
    result = {}
    for horizon, group in frame.groupby("horizon_step"):
        # Overlapping forecast issues remain together in their target day.
        result[str(horizon)] = block_bootstrap_ci(
            group["actual"],
            group["p50"],
            blocks=day_blocks(group["target_timestamp"]),
            seed=seed,
            repetitions=repetitions,
        )
    return result
