"""Occupancy forecasting models and causal prediction helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from campus_forecast.exceptions import DataValidationError, LeakageError
from campus_forecast.models.baselines import DirectSklearnForecaster


@dataclass
class SeasonalNaiveOccupancyForecaster:
    seasonal_steps: int = 144
    interval_minutes: int = 10
    _history: pd.DataFrame | None = None

    def fit(self, frame: pd.DataFrame) -> SeasonalNaiveOccupancyForecaster:
        required = {"timestamp", "building_id", "occupancy"}
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise DataValidationError(f"Occupancy frame is missing columns: {missing}")
        self._history = frame.sort_values(["building_id", "timestamp"])[
            ["timestamp", "building_id", "occupancy"]
        ].copy()
        self._history["timestamp"] = pd.to_datetime(self._history["timestamp"], utc=True)
        return self

    def predict(
        self,
        issue_rows: pd.DataFrame,
        *,
        horizon_steps: int,
        allow_future_context: bool = False,
    ) -> pd.DataFrame:
        if self._history is None:
            raise RuntimeError("Occupancy forecaster has not been fitted")
        if allow_future_context:
            raise LeakageError("Operational occupancy prediction cannot use future context")
        required = {"timestamp", "building_id"}
        missing = sorted(required.difference(issue_rows.columns))
        if missing:
            raise DataValidationError(f"Issue rows are missing columns: {missing}")
        result = []
        # Index each building once. Every reference is explicitly bounded by
        # its issue time even though the source contains validation/test rows.
        history_by_building = {
            str(b): g for b, g in self._history.groupby("building_id", sort=False)
        }
        for building, issues in issue_rows.groupby("building_id", sort=False):
            history = history_by_building.get(str(building))
            if history is None or history.empty:
                continue
            times = pd.DatetimeIndex(history["timestamp"]).asi8
            if pd.Index(times).duplicated().any():
                raise DataValidationError(
                    "Duplicate occupancy timestamps require explicit resolution"
                )
            values = history["occupancy"].to_numpy(dtype=float)
            issue_times = pd.DatetimeIndex(pd.to_datetime(issues["timestamp"], utc=True))
            issue_ns = np.repeat(issue_times.asi8, horizon_steps)
            steps = np.tile(np.arange(1, horizon_steps + 1), len(issues))
            target_ns = issue_ns + steps * self.interval_minutes * 60 * 10**9
            reference_ns = target_ns - self.seasonal_steps * self.interval_minutes * 60 * 10**9
            reference_index = np.searchsorted(times, reference_ns)
            safe_index = np.clip(reference_index, 0, len(times) - 1)
            exact = (
                (reference_index < len(times))
                & (times[safe_index] == reference_ns)
                & (reference_ns <= issue_ns)
            )
            fallback_index = np.searchsorted(times, issue_ns, side="right") - 1
            selected = np.where(exact, safe_index, np.maximum(fallback_index, 0))
            forecast = np.where(fallback_index >= 0, np.maximum(0, values[selected]), np.nan)
            result.append(
                pd.DataFrame(
                    {
                        "issue_timestamp": pd.to_datetime(issue_ns, utc=True),
                        "timestamp": pd.to_datetime(target_ns, utc=True),
                        "building_id": str(building),
                        "horizon_step": steps,
                        "occupancy_pred": forecast,
                    }
                )
            )
        return (
            pd.concat(result, ignore_index=True)
            if result
            else pd.DataFrame(
                columns=[
                    "issue_timestamp",
                    "timestamp",
                    "building_id",
                    "horizon_step",
                    "occupancy_pred",
                ]
            )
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
    def _calendar(timestamps) -> np.ndarray:
        local = pd.DatetimeIndex(timestamps).tz_convert("Asia/Kolkata")
        hour = local.hour.to_numpy() + local.minute.to_numpy() / 60
        dow = local.dayofweek.to_numpy()
        return np.column_stack(
            [
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24),
                np.sin(2 * np.pi * dow / 7),
                np.cos(2 * np.pi * dow / 7),
                (dow < 5).astype(float),
            ]
        )

    def _make_table(self, frame: pd.DataFrame, horizon_steps: int) -> tuple[np.ndarray, np.ndarray]:
        required = {"timestamp", "building_id", "occupancy"}
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise DataValidationError(f"Occupancy frame is missing columns: {missing}")
        rows: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        expected = pd.Timedelta(minutes=10)
        span = self.lookback_steps + horizon_steps
        for _, group in frame.sort_values(["building_id", "timestamp"]).groupby(
            "building_id", sort=False
        ):
            if len(group) < span:
                continue
            timestamps = pd.DatetimeIndex(pd.to_datetime(group["timestamp"], utc=True))
            occupancy = pd.to_numeric(group["occupancy"], errors="coerce").to_numpy(dtype=float)
            windows = np.lib.stride_tricks.sliding_window_view(occupancy, span)
            regular = np.asarray(timestamps[1:] - timestamps[:-1] == expected)
            contiguous = np.lib.stride_tricks.sliding_window_view(regular, span - 1).all(axis=1)
            valid = contiguous & ~np.isnan(windows).any(axis=1)
            if not valid.any():
                continue
            issues = timestamps[self.lookback_steps - 1 : self.lookback_steps - 1 + len(windows)]
            history = windows[valid, : self.lookback_steps][:, ::-1]
            rows.append(np.column_stack([history, self._calendar(issues[valid])]))
            targets.append(windows[valid, self.lookback_steps :])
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
        return np.concatenate(rows), np.concatenate(targets)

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
        *,
        skip_unavailable: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return features and the positions of the issue rows they belong to."""
        required = {"timestamp", "building_id"}
        missing = sorted(required.difference(issue_rows.columns))
        if missing:
            raise DataValidationError(f"Occupancy issue rows are missing columns: {missing}")
        expected = pd.Timedelta(minutes=10)
        lookback = self.lookback_steps
        issue_times = pd.DatetimeIndex(pd.to_datetime(issue_rows["timestamp"], utc=True))
        issue_buildings = issue_rows["building_id"].astype(str).to_numpy()
        output = np.full((len(issue_rows), lookback), np.nan)
        available = np.zeros(len(issue_rows), dtype=bool)
        for building, group in frame.groupby(frame["building_id"].astype(str), sort=False):
            positions = np.flatnonzero(issue_buildings == building)
            if not len(positions):
                continue
            group = group.sort_values("timestamp")
            timestamps = pd.DatetimeIndex(pd.to_datetime(group["timestamp"], utc=True))
            values = pd.to_numeric(group["occupancy"], errors="coerce").to_numpy(dtype=float)
            # Last row at or before each issue; nothing later is ever read.
            last = timestamps.searchsorted(issue_times[positions], side="right") - 1
            long_enough = last >= lookback - 1
            self._reject(~long_enough, "Not enough issue-time occupancy history", skip_unavailable)
            positions, last = positions[long_enough], last[long_enough]
            irregular = np.concatenate(
                [[0], np.cumsum(np.asarray(timestamps[1:] - timestamps[:-1] != expected))]
            )
            regular = irregular[last] == irregular[last - lookback + 1]
            self._reject(
                ~regular,
                "Occupancy issue-time history contains an irregular interval",
                skip_unavailable,
            )
            positions, last = positions[regular], last[regular]
            history = values[last[:, None] - np.arange(lookback)[None, :]]
            complete = ~np.isnan(history).any(axis=1)
            self._reject(
                ~complete,
                "Occupancy issue-time history contains missing values",
                skip_unavailable,
            )
            output[positions[complete]] = history[complete]
            available[positions[complete]] = True
        self._reject(~available, "Not enough issue-time occupancy history", skip_unavailable)
        kept = np.flatnonzero(available)
        if not len(kept):
            return np.empty((0, lookback + 5)), kept
        return np.column_stack([output[kept], self._calendar(issue_times[kept])]), kept

    @staticmethod
    def _reject(failed: np.ndarray, message: str, skip: bool) -> None:
        if failed.any() and not skip:
            raise DataValidationError(message)

    def predict(
        self,
        frame: pd.DataFrame,
        issue_rows: pd.DataFrame,
        *,
        horizon_steps: int,
        skip_unavailable: bool = False,
    ) -> pd.DataFrame:
        """Forecast each issue; optionally omit issues lacking complete history."""
        features, kept = self._prediction_features(
            frame, issue_rows, skip_unavailable=skip_unavailable
        )
        issues = pd.DatetimeIndex(pd.to_datetime(issue_rows["timestamp"], utc=True))[kept]
        buildings = issue_rows["building_id"].astype(str).to_numpy()[kept]
        predictions = (
            self.predict_from_windows(features)[:, :horizon_steps]
            if len(kept)
            else np.empty((0, horizon_steps))
        )
        steps = np.tile(np.arange(1, horizon_steps + 1), len(kept))
        repeated = issues.repeat(horizon_steps)
        return pd.DataFrame(
            {
                "issue_timestamp": repeated,
                "timestamp": repeated + pd.to_timedelta(10 * steps, unit="min"),
                "building_id": np.repeat(buildings, horizon_steps),
                "horizon_step": steps,
                "occupancy_pred": predictions.reshape(-1),
            }
        )
