"""Duration-based energy grids with explicit measurement completeness."""

from __future__ import annotations

import numpy as np
import pandas as pd

from campus_forecast.exceptions import DataValidationError
from campus_forecast.schema import EnergyMeasurementConfig, MeasurementSemantics


def energy_coverage_grid(
    frame: pd.DataFrame, config: EnergyMeasurementConfig, *, interval: str = "10min"
) -> pd.DataFrame:
    """Split integration segments at grid edges and report observed/valid time.

    Grid labels are interval *end* timestamps: a total is never made available
    at the start of its measurement interval. Across a long gap the supported
    observation duration is capped at one declared source interval, even when
    the raw conversion policy requests unrestricted integration. Coverage is
    about observations, not an assumption that the last reading persisted.
    Partial energy is retained separately and is never inflated to a full bin.
    """
    if config.expected_interval_minutes is None:
        raise DataValidationError("Coverage requires an explicit expected source interval")
    pieces = []
    width = pd.Timedelta(interval).total_seconds()
    expected = config.expected_interval_minutes * 60
    for building, group in frame.groupby("building_id", sort=False):
        group = group.sort_values("timestamp").reset_index(drop=True)
        times = pd.to_datetime(group["timestamp"], utc=True)
        if times.duplicated().any():
            raise DataValidationError(
                f"Duplicate energy timestamps for {building}; resolve explicitly before integration"
            )
        starts = times.astype("int64").to_numpy() / 1e9
        if config.semantics == MeasurementSemantics.CUMULATIVE_ENERGY:
            # A counter difference belongs to the preceding elapsed interval.
            ends = starts.copy()
            starts = np.r_[starts[0], starts[:-1]]
        else:
            final_duration = (
                expected
                if config.last_interval_policy == "expected_duration"
                or config.semantics == MeasurementSemantics.INTERVAL_ENERGY
                else 0
            )
            ends = np.r_[starts[1:], starts[-1] + final_duration]
        durations = ends - starts
        supported = np.where(durations > expected * config.gap_factor, expected, durations)
        observed_ends = starts + np.maximum(supported, 0)
        raw_energy = pd.to_numeric(group[config.target_column], errors="coerce").to_numpy(
            dtype=float
        )
        valid = np.isfinite(raw_energy) & (raw_energy >= 0) & (durations > 0)
        # Raw converter may reject or clip a long gap. Reconstruct its density
        # from the explicit source power, then integrate only supported time.
        if config.semantics == MeasurementSemantics.INSTANTANEOUS_POWER:
            source = pd.to_numeric(group["source_value"], errors="coerce").to_numpy(dtype=float)
            factor = (1000 if config.source_unit.value == "kW" else 1) / (
                1000 if config.target_unit.value == "kWh" else 1
            )
            density = source * factor / 3600
            valid &= np.isfinite(source) & (source >= 0)
        else:
            density = np.divide(
                raw_energy, durations, out=np.zeros_like(raw_energy), where=durations > 0
            )
        lower = np.floor(starts[0] / width) * width
        upper = max(ends[-1], lower + width)
        bin_edges = np.arange(lower, np.ceil(upper / width) * width + width / 2, width)
        edges = np.unique(np.r_[bin_edges, starts, observed_ends])
        edges = edges[(edges >= bin_edges[0]) & (edges <= bin_edges[-1])]
        left = edges[:-1]
        lengths = np.diff(edges)
        source_index = np.searchsorted(starts, left, side="right") - 1
        safe_index = np.clip(source_index, 0, len(starts) - 1)
        observed = (source_index >= 0) & (left < observed_ends[safe_index])
        usable = observed & valid[safe_index]
        bins = np.searchsorted(bin_edges, left, side="right") - 1
        count = len(bin_edges) - 1
        observed_time = np.bincount(bins, weights=lengths * observed, minlength=count)
        valid_time = np.bincount(bins, weights=lengths * usable, minlength=count)
        energy = np.bincount(
            bins, weights=lengths * np.where(usable, density[safe_index], 0), minlength=count
        )
        coverage = np.clip(valid_time / width, 0, 1)
        accepted = coverage + 1e-9 >= config.minimum_coverage
        pieces.append(
            pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(bin_edges[1:], unit="s", utc=True),
                    "building_id": str(building),
                    "expected_duration_seconds": width,
                    "observed_duration_seconds": observed_time,
                    "valid_duration_seconds": valid_time,
                    "energy_coverage_percent": coverage * 100,
                    "calculated_energy": np.where(valid_time > 0, energy, np.nan),
                    config.target_column: np.where(accepted, energy, np.nan),
                    "energy_completeness": np.where(
                        coverage >= 1 - 1e-9,
                        "complete",
                        np.where(accepted, "partial_accepted", "incomplete"),
                    ),
                }
            )
        )
    return pd.concat(pieces, ignore_index=True)


def coverage_sensitivity(grid: pd.DataFrame, thresholds=(0.8, 0.9, 0.95, 1.0)) -> list[dict]:
    return [
        {
            "minimum_coverage": value,
            "accepted_intervals": int(
                (grid["energy_coverage_percent"] >= value * 100 - 1e-7).sum()
            ),
            "total_intervals": len(grid),
        }
        for value in thresholds
    ]
