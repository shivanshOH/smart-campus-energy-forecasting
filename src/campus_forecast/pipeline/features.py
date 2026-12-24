"""Calendar, historical and future-known feature construction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from campus_forecast.exceptions import DataValidationError, LeakageError
from campus_forecast.schema import FeatureConfiguration, OccupancyMode

CALENDAR_COLUMNS = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "working_day",
    "high_activity",
]


def build_calendar_features(
    frame: pd.DataFrame, *, timestamp_column: str = "timestamp"
) -> pd.DataFrame:
    """Add cyclical calendar features known at forecast issue time and in advance."""

    if timestamp_column not in frame:
        raise DataValidationError(f"Missing timestamp column: {timestamp_column}")
    output = frame.copy()
    timestamps = pd.to_datetime(output[timestamp_column], utc=True).dt.tz_convert("Asia/Kolkata")
    hour = timestamps.dt.hour + timestamps.dt.minute / 60
    dow = timestamps.dt.dayofweek
    month = timestamps.dt.month
    output["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    output["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    output["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    output["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    output["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    output["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    if "working_day" not in output:
        # A weekday fallback is reproducible but should be replaced by the
        # institute calendar for research runs.
        output["working_day"] = (dow < 5).astype(float)
    else:
        output["working_day"] = pd.to_numeric(output["working_day"], errors="coerce")
    if "high_activity" not in output:
        output["high_activity"] = output["working_day"]
    else:
        output["high_activity"] = pd.to_numeric(output["high_activity"], errors="coerce")
    return output


def feature_columns_for(
    configuration: FeatureConfiguration,
    *,
    energy_column: str = "energy_wh",
) -> list[str]:
    """Return sequence features for a configuration.

    Future occupancy is intentionally not included in this historical feature
    list; it is represented as a separately named future feature by
    :func:`make_issue_table` after an occupancy forecast is supplied.
    """

    if configuration == FeatureConfiguration.ENERGY_ONLY:
        return [energy_column]
    if configuration == FeatureConfiguration.ENERGY_CALENDAR:
        return [energy_column, *CALENDAR_COLUMNS]
    if configuration == FeatureConfiguration.ENERGY_WEATHER_CALENDAR:
        return [energy_column, "temperature_c", "humidity_pct", *CALENDAR_COLUMNS]
    if configuration == FeatureConfiguration.HISTORICAL_OCCUPANCY:
        return [energy_column, "occupancy", "temperature_c", "humidity_pct", *CALENDAR_COLUMNS]
    if configuration in {
        FeatureConfiguration.PREDICTED_OCCUPANCY,
        FeatureConfiguration.ORACLE_OCCUPANCY,
    }:
        return [energy_column, "temperature_c", "humidity_pct", *CALENDAR_COLUMNS]
    raise ValueError(f"Unsupported feature configuration: {configuration}")


@dataclass
class SupervisedIssueTable:
    features: pd.DataFrame
    targets: pd.DataFrame
    issue_timestamps: pd.Series
    target_timestamps: pd.DataFrame
    building_ids: pd.Series


def make_issue_table(
    frame: pd.DataFrame,
    *,
    configuration: FeatureConfiguration,
    lookback_steps: int = 144,
    horizon_steps: int = 1,
    interval_minutes: int = 10,
    occupancy_mode: OccupancyMode | None = None,
    occupancy_prediction_column: str = "occupancy_pred",
    predicted_occupancy: pd.DataFrame | None = None,
    energy_column: str = "energy_wh",
) -> SupervisedIssueTable:
    """Create direct multi-horizon tabular samples from issue-time information.

    The resulting rows contain historical lags, known future calendar fields,
    and, only for the explicit predicted/oracle configurations, future
    occupancy values. Future observed weather is never copied into features.
    """

    if configuration == FeatureConfiguration.PREDICTED_OCCUPANCY:
        occupancy_mode = occupancy_mode or OccupancyMode.PREDICTED
    elif configuration == FeatureConfiguration.ORACLE_OCCUPANCY:
        occupancy_mode = occupancy_mode or OccupancyMode.ORACLE
    else:
        occupancy_mode = occupancy_mode or OccupancyMode.NONE
    if (
        occupancy_mode == OccupancyMode.ORACLE
        and configuration != FeatureConfiguration.ORACLE_OCCUPANCY
    ):
        raise LeakageError("Oracle occupancy requires the explicit oracle feature configuration")
    if (
        occupancy_mode == OccupancyMode.PREDICTED
        and predicted_occupancy is None
        and occupancy_prediction_column not in frame
    ):
        raise DataValidationError(
            f"Predicted occupancy configuration requires {occupancy_prediction_column!r}"
        )
    if (
        occupancy_mode == OccupancyMode.PREDICTED
        and predicted_occupancy is None
        and horizon_steps > 1
    ):
        raise LeakageError(
            "Multi-horizon occupancy features require issue-keyed forecasts; target-only forecasts can have later issue times"
        )
    required = {
        "timestamp",
        "building_id",
        energy_column,
        *feature_columns_for(configuration, energy_column=energy_column),
    }
    prepared = build_calendar_features(frame).sort_values(["building_id", "timestamp"])
    missing = sorted(required.difference(prepared.columns))
    if missing:
        raise DataValidationError(f"Issue table is missing columns: {missing}")

    interval = pd.Timedelta(minutes=interval_minutes)
    historical_columns = feature_columns_for(configuration, energy_column=energy_column)
    future_calendar = (
        [] if configuration == FeatureConfiguration.ENERGY_ONLY else list(CALENDAR_COLUMNS)
    )
    steps = range(1, horizon_steps + 1)
    keyed = None
    if predicted_occupancy is not None:
        keyed = predicted_occupancy.copy()
        keyed["building_id"] = keyed["building_id"].astype(str)
        keyed["issue_timestamp"] = pd.to_datetime(keyed["issue_timestamp"], utc=True)
        keyed["timestamp"] = pd.to_datetime(keyed["timestamp"], utc=True)
        keys = ["building_id", "issue_timestamp", "timestamp", "horizon_step"]
        if keyed.duplicated(keys).any():
            raise DataValidationError("Occupancy forecast keys must be unique")
        # A forecast is usable only for the target its own horizon step names.
        keyed = keyed.loc[
            keyed["timestamp"] == keyed["issue_timestamp"] + keyed["horizon_step"] * interval
        ]

    feature_names = [
        f"{column}_lag_{lag}" for lag in range(lookback_steps) for column in historical_columns
    ]
    uses_future_occupancy = occupancy_mode in {OccupancyMode.PREDICTED, OccupancyMode.ORACLE}
    for step in steps:
        feature_names.extend(f"future_{column}_h{step}" for column in future_calendar)
        if uses_future_occupancy:
            feature_names.append(f"future_occupancy_h{step}")
    target_names = [f"energy_h{step}" for step in steps]

    feature_blocks: list[np.ndarray] = []
    target_blocks: list[np.ndarray] = []
    issue_blocks: list[pd.Series] = []
    buildings: list[str] = []
    for building_id, group in prepared.groupby("building_id", sort=False):
        group = group.sort_values("timestamp").reset_index(drop=True)
        count = len(group) - horizon_steps - lookback_steps + 1
        if count <= 0:
            continue
        timestamps = pd.to_datetime(group["timestamp"], utc=True)
        # Every window below is an index-aligned view: row i is issued at
        # ends[i], reads history up to and including it, and targets after it.
        ends = np.arange(lookback_steps - 1, lookback_steps - 1 + count)

        def history_all(flags, ends=ends):
            """All flags hold in the lookback window ending at each issue."""
            total = np.concatenate([[0], np.cumsum(flags)])
            return total[ends + 1] - total[ends + 1 - lookback_steps] == lookback_steps

        def future_all(flags, ends=ends):
            total = np.concatenate([[0], np.cumsum(flags)])
            return total[ends + 1 + horizon_steps] - total[ends + 1] == horizon_steps

        regular = timestamps.diff().eq(interval).to_numpy()
        total = np.concatenate([[0], np.cumsum(regular)])
        span = lookback_steps + horizon_steps - 1
        valid = total[ends + 1 + horizon_steps] - total[ends + 2 - lookback_steps] == span
        valid &= history_all(group[historical_columns].notna().all(axis=1).to_numpy())
        valid &= future_all(group[energy_column].notna().to_numpy())
        if future_calendar:
            valid &= future_all(group[future_calendar].notna().all(axis=1).to_numpy())
        predicted = None
        if occupancy_mode == OccupancyMode.ORACLE:
            valid &= future_all(group["occupancy"].notna().to_numpy())
            if "occupancy_observed" in group:
                valid &= future_all(group["occupancy_observed"].astype(bool).to_numpy())
        elif occupancy_mode == OccupancyMode.PREDICTED:
            if keyed is not None:
                own = keyed.loc[keyed["building_id"] == str(building_id)]
                predicted = (
                    own.set_index(["issue_timestamp", "horizon_step"])["occupancy_pred"]
                    .unstack("horizon_step")
                    .reindex(index=pd.DatetimeIndex(timestamps.iloc[ends]), columns=list(steps))
                    .to_numpy(dtype=float)
                )
                valid &= ~np.isnan(predicted).any(axis=1)
            else:
                valid &= future_all(group[occupancy_prediction_column].notna().to_numpy())
        if not valid.any():
            continue
        selected = ends[valid]
        history_index = selected[:, None] - np.arange(lookback_steps)[None, :]
        future_index = selected[:, None] + np.arange(1, horizon_steps + 1)[None, :]
        history_values = group[historical_columns].to_numpy(dtype=float)
        parts = [history_values[history_index].reshape(len(selected), -1)]
        future_parts = []
        if future_calendar:
            future_parts.append(group[future_calendar].to_numpy(dtype=float)[future_index])
        if uses_future_occupancy:
            if predicted is not None:
                occupancy_values = predicted[valid]
            else:
                source = (
                    "occupancy"
                    if occupancy_mode == OccupancyMode.ORACLE
                    else occupancy_prediction_column
                )
                occupancy_values = group[source].to_numpy(dtype=float)[future_index]
            future_parts.append(occupancy_values[:, :, None])
        if future_parts:
            parts.append(np.concatenate(future_parts, axis=2).reshape(len(selected), -1))
        feature_blocks.append(np.concatenate(parts, axis=1))
        target_blocks.append(group[energy_column].to_numpy(dtype=float)[future_index])
        issue_blocks.append(timestamps.iloc[selected])
        buildings.extend([str(building_id)] * len(selected))

    if not feature_blocks:
        return SupervisedIssueTable(
            features=pd.DataFrame(),
            targets=pd.DataFrame(),
            issue_timestamps=pd.Series(pd.to_datetime([], utc=True), name="issue_timestamp"),
            target_timestamps=pd.DataFrame(),
            building_ids=pd.Series([], name="building_id", dtype="string"),
        )
    issues = pd.concat(issue_blocks, ignore_index=True).rename("issue_timestamp")
    return SupervisedIssueTable(
        features=pd.DataFrame(np.concatenate(feature_blocks), columns=feature_names),
        targets=pd.DataFrame(np.concatenate(target_blocks), columns=target_names),
        issue_timestamps=issues,
        target_timestamps=pd.DataFrame(
            {name: issues + step * interval for step, name in zip(steps, target_names, strict=True)}
        ),
        building_ids=pd.Series(buildings, name="building_id", dtype="string"),
    )
