"""Original row-by-row builders, kept only as the reference for equivalence tests.

These are the implementations that produced every result saved before
25 December 2026. Do not optimise or "fix" them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from campus_forecast.exceptions import (
    DataUnavailableError,
    DataValidationError,
    LeakageError,
)
from campus_forecast.models.baselines import DirectSklearnForecaster
from campus_forecast.models.occupancy import SeasonalNaiveOccupancyForecaster
from campus_forecast.pipeline.features import (
    CALENDAR_COLUMNS,
    SupervisedIssueTable,
    build_calendar_features,
    feature_columns_for,
)
from campus_forecast.schema import FeatureConfiguration, OccupancyMode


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

    features: list[dict[str, float | str]] = []
    targets: list[dict[str, float]] = []
    issues: list[pd.Timestamp] = []
    target_times: list[dict[str, pd.Timestamp]] = []
    buildings: list[str] = []
    expected_delta = pd.Timedelta(minutes=interval_minutes)
    historical_columns = feature_columns_for(configuration, energy_column=energy_column)
    future_calendar = (
        [] if configuration == FeatureConfiguration.ENERGY_ONLY else list(CALENDAR_COLUMNS)
    )
    prediction_lookup = None
    if predicted_occupancy is not None:
        keyed = predicted_occupancy.copy()
        keyed["building_id"] = keyed["building_id"].astype(str)
        keyed["issue_timestamp"] = pd.to_datetime(keyed["issue_timestamp"], utc=True)
        keyed["timestamp"] = pd.to_datetime(keyed["timestamp"], utc=True)
        keys = ["building_id", "issue_timestamp", "timestamp", "horizon_step"]
        if keyed.duplicated(keys).any():
            raise DataValidationError("Occupancy forecast keys must be unique")
        prediction_lookup = keyed.set_index(keys)["occupancy_pred"].to_dict()

    for building_id, group in prepared.groupby("building_id", sort=False):
        group = group.sort_values("timestamp").reset_index(drop=True)
        timestamps = pd.to_datetime(group["timestamp"], utc=True)
        for end in range(lookback_steps - 1, len(group) - horizon_steps):
            history_times = timestamps.iloc[end - lookback_steps + 1 : end + 1]
            future_times = timestamps.iloc[end + 1 : end + horizon_steps + 1]
            all_times = pd.concat([history_times, future_times])
            if all_times.diff().dropna().ne(expected_delta).any():
                continue
            history = group.iloc[end - lookback_steps + 1 : end + 1]
            future = group.iloc[end + 1 : end + horizon_steps + 1]
            if history[historical_columns].isna().any().any() or future[energy_column].isna().any():
                continue
            # Calendar fields are known in advance but still need to be
            # present in the supplied calendar source.
            if future[future_calendar].isna().any().any():
                continue
            if occupancy_mode == OccupancyMode.ORACLE and future["occupancy"].isna().any():
                continue
            if (
                occupancy_mode == OccupancyMode.ORACLE
                and "occupancy_observed" in future
                and not future["occupancy_observed"].all()
            ):
                continue
            predicted_values: list[float] = []
            if occupancy_mode == OccupancyMode.PREDICTED:
                if predicted_occupancy is not None:
                    predicted_values = []
                    for step, target_timestamp in enumerate(future_times, start=1):
                        value = prediction_lookup.get(
                            (str(building_id), timestamps.iloc[end], target_timestamp, step), np.nan
                        )
                        if pd.isna(value):
                            predicted_values = []
                            break
                        predicted_values.append(float(value))
                    if len(predicted_values) != horizon_steps:
                        continue
                else:
                    if future[occupancy_prediction_column].isna().any():
                        continue
                    predicted_values = [
                        float(value) for value in future[occupancy_prediction_column]
                    ]

            row: dict[str, float | str] = {}
            for lag, (_, historic_row) in enumerate(history.iloc[::-1].iterrows()):
                for column in historical_columns:
                    row[f"{column}_lag_{lag}"] = float(historic_row[column])
            for step, (_, future_row) in enumerate(future.iterrows(), start=1):
                for column in future_calendar:
                    row[f"future_{column}_h{step}"] = float(future_row[column])
                if occupancy_mode == OccupancyMode.PREDICTED:
                    row[f"future_occupancy_h{step}"] = predicted_values[step - 1]
                elif occupancy_mode == OccupancyMode.ORACLE:
                    row[f"future_occupancy_h{step}"] = float(future_row["occupancy"])
            features.append(row)
            targets.append(
                {
                    f"energy_h{step}": float(value)
                    for step, value in enumerate(future[energy_column], 1)
                }
            )
            issues.append(pd.Timestamp(timestamps.iloc[end]))
            target_times.append(
                {
                    f"energy_h{step}": pd.Timestamp(value)
                    for step, value in enumerate(future_times, 1)
                }
            )
            buildings.append(str(building_id))

    target_frame = pd.DataFrame(targets)
    feature_frame = pd.DataFrame(features)
    target_time_frame = pd.DataFrame(target_times)
    if not feature_frame.empty:
        feature_frame = feature_frame.astype(float)
    return SupervisedIssueTable(
        features=feature_frame,
        targets=target_frame,
        issue_timestamps=pd.Series(pd.to_datetime(issues, utc=True), name="issue_timestamp"),
        target_timestamps=target_time_frame,
        building_ids=pd.Series(buildings, name="building_id", dtype="string"),
    )


class TreeOccupancyForecaster:
    """Direct tree occupancy model using lagged occupancy and known calendar."""

    def __init__(self, *, lookback_steps: int = 144, random_state: int = 42) -> None:
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.lookback_steps = lookback_steps
        self.random_state = random_state
        self._model = DirectSklearnForecaster(
            estimator_factory=lambda: HistGradientBoostingRegressor(random_state=random_state)
        )
        self._feature_columns: list[str] = []

    @staticmethod
    def _calendar(row: pd.Series) -> list[float]:
        timestamp = pd.Timestamp(row["timestamp"]).tz_convert("Asia/Kolkata")
        hour = timestamp.hour + timestamp.minute / 60
        dow = timestamp.dayofweek
        return [
            float(np.sin(2 * np.pi * hour / 24)),
            float(np.cos(2 * np.pi * hour / 24)),
            float(np.sin(2 * np.pi * dow / 7)),
            float(np.cos(2 * np.pi * dow / 7)),
            float(dow < 5),
        ]

    def _make_table(self, frame: pd.DataFrame, horizon_steps: int) -> tuple[np.ndarray, np.ndarray]:
        required = {"timestamp", "building_id", "occupancy"}
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise DataValidationError(f"Occupancy frame is missing columns: {missing}")
        rows: list[list[float]] = []
        targets: list[list[float]] = []
        expected = pd.Timedelta(minutes=10)
        for _, group in frame.sort_values(["building_id", "timestamp"]).groupby(
            "building_id", sort=False
        ):
            group = group.reset_index(drop=True)
            timestamps = pd.to_datetime(group["timestamp"], utc=True)
            occupancy = pd.to_numeric(group["occupancy"], errors="coerce").to_numpy()
            for end in range(self.lookback_steps - 1, len(group) - horizon_steps):
                history_times = timestamps.iloc[end - self.lookback_steps + 1 : end + 1]
                future_times = timestamps.iloc[end + 1 : end + horizon_steps + 1]
                if pd.concat([history_times, future_times]).diff().dropna().ne(expected).any():
                    continue
                history = occupancy[end - self.lookback_steps + 1 : end + 1]
                future = occupancy[end + 1 : end + horizon_steps + 1]
                if np.isnan(history).any() or np.isnan(future).any():
                    continue
                rows.append([*history[::-1], *self._calendar(group.iloc[end])])
                targets.append(list(future))
        if not rows:
            raise DataValidationError("No complete occupancy windows were available")
        self._feature_columns = [
            *[f"occupancy_lag_{i}" for i in range(self.lookback_steps)],
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "working_day",
        ]
        return np.asarray(rows, dtype=float), np.asarray(targets, dtype=float)

    def fit(self, frame: pd.DataFrame, *, horizon_steps: int = 1) -> TreeOccupancyForecaster:
        x, y = self._make_table(frame, horizon_steps)
        self._model.fit(x, y)
        return self

    def predict_from_windows(self, features: np.ndarray) -> np.ndarray:
        predictions = self._model.predict(features)
        return np.maximum(predictions, 0.0)

    def _prediction_features(
        self,
        frame: pd.DataFrame,
        issue_rows: pd.DataFrame,
    ) -> np.ndarray:
        required = {"timestamp", "building_id"}
        missing = sorted(required.difference(issue_rows.columns))
        if missing:
            raise DataValidationError(f"Occupancy issue rows are missing columns: {missing}")
        expected = pd.Timedelta(minutes=10)
        rows: list[list[float]] = []
        history = frame.copy()
        history["timestamp"] = pd.to_datetime(history["timestamp"], utc=True)
        for _, issue_row in issue_rows.iterrows():
            issue = pd.Timestamp(issue_row["timestamp"])
            building = str(issue_row["building_id"])
            group = history.loc[
                (history["building_id"].astype(str) == building) & (history["timestamp"] <= issue)
            ].sort_values("timestamp")
            if len(group) < self.lookback_steps:
                raise DataValidationError(
                    "Not enough issue-time occupancy history for tree prediction"
                )
            group = group.tail(self.lookback_steps).reset_index(drop=True)
            if group["timestamp"].diff().dropna().ne(expected).any():
                raise DataValidationError(
                    "Occupancy issue-time history contains an irregular interval"
                )
            values = pd.to_numeric(group["occupancy"], errors="coerce").to_numpy(dtype=float)
            if np.isnan(values).any():
                raise DataValidationError("Occupancy issue-time history contains missing values")
            rows.append([*values[::-1], *self._calendar(pd.Series({"timestamp": issue}))])
        return np.asarray(rows, dtype=float)

    def predict(
        self,
        frame: pd.DataFrame,
        issue_rows: pd.DataFrame,
        *,
        horizon_steps: int,
    ) -> pd.DataFrame:
        features = self._prediction_features(frame, issue_rows)
        predictions = self.predict_from_windows(features)
        result: list[dict[str, object]] = []
        for row_index, (_, issue_row) in enumerate(issue_rows.iterrows()):
            issue = pd.Timestamp(issue_row["timestamp"])
            building = str(issue_row["building_id"])
            for step in range(1, horizon_steps + 1):
                result.append(
                    {
                        "issue_timestamp": issue,
                        "timestamp": issue + pd.Timedelta(minutes=10 * step),
                        "building_id": building,
                        "horizon_step": step,
                        "occupancy_pred": float(predictions[row_index, step - 1]),
                    }
                )
        return pd.DataFrame(result)


def _occupancy_prediction_table(
    frame: pd.DataFrame,
    *,
    train_end: pd.Timestamp,
    horizon_steps: int,
    model_name: str = "seasonal_naive",
    lookback_steps: int = 144,
    seasonal_steps: int = 144,
    interval_minutes: int = 10,
    refit_interval_steps: int = 144,
    include_training_issues: bool = True,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Create occupancy predictions keyed by issue and target timestamp."""

    if "occupancy" not in frame:
        raise DataValidationError("Occupancy predictions require an occupancy column")
    output = frame.copy().sort_values(["building_id", "timestamp"]).reset_index(drop=True)
    output["timestamp"] = pd.to_datetime(output["timestamp"], utc=True)
    issue_rows = output[["timestamp", "building_id"]].drop_duplicates()
    model_key = model_name.lower().replace("-", "_")
    if model_key in {"seasonal_naive", "seasonal", "naive"}:
        forecaster = SeasonalNaiveOccupancyForecaster(
            seasonal_steps=seasonal_steps,
            interval_minutes=interval_minutes,
        )
        # Seasonal naive has no learned parameters. Retain the complete
        # history so issue-time predictions can use observations that became
        # available during validation/test, while predict() filters every
        # lookup to the issue timestamp.
        forecaster.fit(output)
        return forecaster.predict(issue_rows, horizon_steps=horizon_steps)
    if model_key in {"tree", "hist_gradient_boosting", "lightgbm"}:
        minimum_issue_time = pd.Timestamp(output["timestamp"].min()) + pd.Timedelta(
            minutes=interval_minutes * lookback_steps
        )
        issue_rows = issue_rows.loc[issue_rows["timestamp"] >= minimum_issue_time]
        if not include_training_issues:
            issue_rows = issue_rows.loc[issue_rows["timestamp"] > train_end]
        # Expanding-window blocks: refit at the first issue in each block,
        # using labels strictly earlier than that issue. Reusing that fitted
        # model within the block remains out of sample for EVERY issue.
        predictions = []
        forecaster = None
        last_fit_issue = None
        fitted_cutoff = None
        frozen = False
        fallback = SeasonalNaiveOccupancyForecaster(
            seasonal_steps=seasonal_steps, interval_minutes=interval_minutes
        ).fit(output)
        for issue, rows in issue_rows.groupby("timestamp", sort=True):
            validation_or_test = issue > train_end
            should_refit = (validation_or_test and not frozen) or (
                not validation_or_test
                and (
                    last_fit_issue is None
                    or issue - last_fit_issue
                    >= pd.Timedelta(minutes=refit_interval_steps * interval_minutes)
                )
            )
            if should_refit:
                allowed = output.loc[
                    (output["timestamp"] < issue) & (output["timestamp"] <= train_end)
                ]
                candidate = TreeOccupancyForecaster(
                    lookback_steps=lookback_steps, random_state=random_seed
                )
                try:
                    candidate.fit(allowed, horizon_steps=horizon_steps)
                    forecaster = candidate
                    fitted_cutoff = allowed["timestamp"].max()
                except DataValidationError:
                    forecaster = None
                last_fit_issue = issue
                frozen = validation_or_test
            for _, row in rows.iterrows():
                one_issue = pd.DataFrame([row])
                if forecaster is None:
                    result = fallback.predict(one_issue, horizon_steps=horizon_steps)
                    result["generation_method"] = "causal_seasonal_warmup"
                else:
                    try:
                        result = forecaster.predict(output, one_issue, horizon_steps=horizon_steps)
                    except DataValidationError:
                        continue
                    result["generation_method"] = (
                        "expanding_window_tree"
                        if not validation_or_test
                        else "frozen_training_tree"
                    )
                result["fit_target_end"] = fitted_cutoff if forecaster is not None else pd.NaT
                predictions.append(result)
        if not predictions:
            raise DataUnavailableError("No causal occupancy prediction windows")
        return pd.concat(predictions, ignore_index=True)
    raise DataValidationError(f"Unknown occupancy model {model_name!r}; use seasonal_naive or tree")
