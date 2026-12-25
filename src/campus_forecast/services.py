"""Application services shared by the API and command-line workflows."""

from __future__ import annotations

import json
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from campus_forecast.data.clock import CLOCK_PROTOCOL
from campus_forecast.data.loader import (
    IBlendLoader,
    discover_files,
    merge_modalities,
    normalize_source,
    read_official_building_power,
)
from campus_forecast.evaluation.experiments import ExperimentManager
from campus_forecast.evaluation.metrics import evaluate_point, evaluate_probabilistic
from campus_forecast.evaluation.robustness import (
    CorruptionConfig,
    corrupt_frame,
    degradation_percent,
    impute_frame,
)
from campus_forecast.evaluation.transfer import transferability_matrix
from campus_forecast.exceptions import DataUnavailableError, DataValidationError
from campus_forecast.models.baselines import (
    LagBaselineForecaster,
    NormalizedForecaster,
    sklearn_model_suite,
)
from campus_forecast.models.energy import DecodeLSTMRegressor, GRURegressor
from campus_forecast.models.occupancy import (
    SeasonalNaiveOccupancyForecaster,
    TreeOccupancyForecaster,
)
from campus_forecast.models.probabilistic import (
    ConformalIntervalCalibrator,
    QuantileDirectForecaster,
)
from campus_forecast.pipeline.features import (
    build_calendar_features,
    feature_columns_for,
    make_issue_table,
)
from campus_forecast.pipeline.preprocessing import CausalImputer, TrainOnlyMinMaxScaler
from campus_forecast.pipeline.splits import chronological_split
from campus_forecast.schema import (
    HORIZONS,
    EnergyMeasurementConfig,
    ExperimentRecord,
    FeatureConfiguration,
    ImputationStrategy,
)
from campus_forecast.utils import json_dump, stable_hash

BUILDING_CATEGORIES = {
    "academic": "academic",
    "acb": "academic",
    "lecture": "academic",
    "lcb": "academic",
    "library": "library",
    "lib": "library",
    "lb": "library",
    "dining": "dining",
    "db": "dining",
    "facilities": "facilities",
    "fb": "facilities",
    "srb": "facilities",
    "boys": "hostel",
    "boys_hostel": "hostel",
    "bh": "hostel",
    "girls": "hostel",
    "girls_hostel": "hostel",
    "gh": "hostel",
}


def _infer_building(path: Path) -> str:
    name = path.stem.strip().lower().replace(" ", "_")
    for token in ("energy", "power", "occupancy", "weather", "calendar"):
        name = name.replace(token, "")
    name = name.strip("_-.")
    return name or path.stem


def load_dataset_directory(
    root: str | Path,
    *,
    timezone: str = "Asia/Kolkata",
    energy_config: EnergyMeasurementConfig | None = None,
    require_energy: bool = True,
    building_id: str | None = None,
) -> dict[str, pd.DataFrame | None]:
    """Load a conventional I-BLEND directory without inventing absent modalities."""

    discovered = discover_files(root)
    from campus_forecast.data.provenance import source_provenance

    provenance = source_provenance(root, discovered)
    loader = IBlendLoader(timezone=timezone)

    def load_many(kind: str) -> pd.DataFrame | None:
        frames: list[pd.DataFrame] = []
        for path in discovered.get(kind, []):
            if kind == "energy" and path.name == "all_buildings_power.csv":
                from campus_forecast.data.coverage import energy_coverage_grid

                if energy_config is None:
                    raise DataValidationError(
                        "Official power requires an explicit measurement configuration"
                    )
                for building, raw in read_official_building_power(path, building_id):
                    from campus_forecast.data.download import file_hashes

                    cache_id = stable_hash(
                        {
                            "sources": provenance["fingerprint"],
                            "measurement": energy_config.to_dict(),
                            "building": building,
                            "grid_protocol": "duration-v1",
                            "clock": CLOCK_PROTOCOL,
                        }
                    )
                    cache = Path("data/processed/i_blend") / f"{cache_id}.csv"
                    metadata_path = cache.with_suffix(".json")
                    if cache.exists() and metadata_path.exists():
                        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                        if file_hashes(cache)[0] == metadata["sha256"]:
                            grid = pd.read_csv(cache, float_precision="round_trip")
                            grid["timestamp"] = pd.to_datetime(grid["timestamp"], utc=True)
                            grid.attrs.update(metadata["attributes"])
                            frames.append(grid)
                            continue
                    converted = normalize_source(
                        raw,
                        source_kind="energy",
                        building_id=building,
                        timezone=timezone,
                        energy_config=energy_config,
                    )
                    grid = energy_coverage_grid(converted, energy_config)
                    grid.attrs.update(converted.attrs)
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    temporary = cache.with_name(cache.name + f".{uuid4().hex}.tmp")
                    try:
                        grid.to_csv(temporary, index=False)
                        metadata = {
                            "sha256": file_hashes(temporary)[0],
                            "attributes": grid.attrs,
                            "source_fingerprint": provenance["fingerprint"],
                        }
                        temporary.replace(cache)
                        json_dump(metadata, metadata_path)
                    finally:
                        temporary.unlink(missing_ok=True)
                    frames.append(grid)
                continue
            building = _infer_building(path) if kind in {"energy", "occupancy"} else None
            if building_id is not None and building is not None and building != building_id:
                continue
            try:
                frames.append(
                    loader.load(
                        path,
                        source_kind=kind,
                        building_id=building,
                        energy_config=energy_config,
                    )
                )
            except DataValidationError:
                # Re-raise with a source-specific path to avoid hiding malformed files.
                raise DataValidationError(f"Could not load {kind} source {path}")
        if not frames:
            return None
        combined = (
            pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
        )
        combined.attrs.update(frames[0].attrs)
        combined.attrs["source_provenance"] = provenance
        return combined

    energy = load_many("energy") if require_energy else None
    if require_energy and energy is None:
        raise DataUnavailableError("No energy source files were found in the dataset root")
    occupancy = load_many("occupancy")
    weather = load_many("weather")
    calendar = load_many("calendar")
    if weather is not None and "building_id" not in weather:
        weather["building_id"] = "campus"
    return {"energy": energy, "occupancy": occupancy, "weather": weather, "calendar": calendar}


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
        fallback = SeasonalNaiveOccupancyForecaster(
            seasonal_steps=seasonal_steps, interval_minutes=interval_minutes
        ).fit(output)
        issue_rows = issue_rows.sort_values("timestamp", kind="stable")
        refit_interval = pd.Timedelta(minutes=refit_interval_steps * interval_minutes)
        blocks: list[tuple[pd.Timestamp, bool]] = []
        for issue in issue_rows["timestamp"].drop_duplicates():
            validation_or_test = issue > train_end
            if (
                not blocks
                or validation_or_test != blocks[-1][1]
                or (not validation_or_test and issue - blocks[-1][0] >= refit_interval)
            ):
                blocks.append((issue, validation_or_test))
        starts = [start for start, _ in blocks]
        block_of_issue = (
            pd.DatetimeIndex(starts).searchsorted(issue_rows["timestamp"], side="right") - 1
        )
        predictions = []
        for index, (start, validation_or_test) in enumerate(blocks):
            rows = issue_rows.loc[block_of_issue == index]
            allowed = output.loc[
                (output["timestamp"] < start) & (output["timestamp"] <= train_end)
            ]
            forecaster = TreeOccupancyForecaster(
                lookback_steps=lookback_steps, random_state=random_seed
            )
            try:
                forecaster.fit(allowed, horizon_steps=horizon_steps)
            except DataValidationError:
                result = fallback.predict(rows, horizon_steps=horizon_steps)
                result["generation_method"] = "causal_seasonal_warmup"
                result["fit_target_end"] = pd.NaT
            else:
                result = forecaster.predict(
                    output, rows, horizon_steps=horizon_steps, skip_unavailable=True
                )
                result["generation_method"] = (
                    "frozen_training_tree" if validation_or_test else "expanding_window_tree"
                )
                result["fit_target_end"] = allowed["timestamp"].max()
            if not result.empty:
                predictions.append(result)
        if not predictions:
            raise DataUnavailableError("No causal occupancy prediction windows")
        return pd.concat(predictions, ignore_index=True)
    raise DataValidationError(f"Unknown occupancy model {model_name!r}; use seasonal_naive or tree")


def attach_seasonal_predicted_occupancy(
    frame: pd.DataFrame,
    *,
    seasonal_steps: int = 144,
    interval_minutes: int = 10,
) -> pd.DataFrame:
    """Attach a one-step forecast issued one interval before each timestamp.

    This compatibility helper never reads occupancy after the issue timestamp.
    Multi-horizon energy experiments use the issue-keyed table returned by
    ``_occupancy_prediction_table`` instead of a target-only column.
    """

    output = frame.copy().sort_values(["building_id", "timestamp"]).reset_index(drop=True)
    output["timestamp"] = pd.to_datetime(output["timestamp"], utc=True)
    issue_rows = output[["timestamp", "building_id"]].copy()
    issue_rows["timestamp"] = issue_rows["timestamp"] - pd.Timedelta(minutes=interval_minutes)
    forecaster = SeasonalNaiveOccupancyForecaster(
        seasonal_steps=seasonal_steps,
        interval_minutes=interval_minutes,
    )
    forecaster.fit(output)
    predictions = forecaster.predict(issue_rows, horizon_steps=1)
    predictions["timestamp"] = predictions["timestamp"].dt.tz_convert("UTC")
    predictions = predictions.rename(columns={"occupancy_pred": "occupancy_pred"})
    output = output.merge(
        predictions[["timestamp", "building_id", "occupancy_pred"]],
        on=["timestamp", "building_id"],
        how="left",
    )
    return output


def _occupancy_identity(
    feature_configuration: FeatureConfiguration, occupancy_model_name: str, random_seed: int
) -> dict[str, Any]:
    """Occupancy settings that change predictions, for experiment identities."""
    key = occupancy_model_name.lower().replace("-", "_")
    if feature_configuration != FeatureConfiguration.PREDICTED_OCCUPANCY or key in {
        "seasonal_naive",
        "seasonal",
        "naive",
    }:
        return {}
    return {"learned_occupancy_model": key, "occupancy_seed": random_seed}


def _model_for_name(name: str, random_seed: int):
    aliases = {
        "linear": "linear_regression",
        "lr": "linear_regression",
        "tree": "decision_tree",
        "dt": "decision_tree",
        "forest": "random_forest",
        "rf": "random_forest",
    }
    key = aliases.get(name.lower(), name.lower())
    if key in {"persistence", "seasonal_naive"}:
        return LagBaselineForecaster(seasonal_steps=144 if key == "seasonal_naive" else None), key
    if key in {"lstm", "decode_lstm", "decode_style_lstm", "decode-style-lstm"}:
        return DecodeLSTMRegressor(seed=random_seed), "decode_lstm"
    if key in {"gru", "decode_gru"}:
        return GRURegressor(seed=random_seed), "gru"
    suite = sklearn_model_suite(random_state=random_seed)
    if key not in suite:
        raise DataValidationError(
            f"Unknown CPU baseline {name!r}; available: {sorted(suite)}. "
            "Use the PyTorch model module directly for DECODE-style LSTM training."
        )
    return suite[key], key


def _issue_table_to_sequences(
    table: Any,
    *,
    configuration: FeatureConfiguration,
    energy_column: str,
    lookback_steps: int,
) -> np.ndarray:
    """Recover temporal sequences from issue-table lag columns for PyTorch."""

    historical_columns = feature_columns_for(configuration, energy_column=energy_column)
    context_columns = sorted(
        column for column in table.features.columns if str(column).startswith("future_")
    )
    sequences: list[np.ndarray] = []
    for _, row in table.features.iterrows():
        history = np.asarray(
            [
                [float(row[f"{column}_lag_{lag}"]) for column in historical_columns]
                for lag in range(lookback_steps - 1, -1, -1)
            ],
            dtype=np.float32,
        )
        if context_columns:
            context = np.asarray(
                [float(row[column]) for column in context_columns], dtype=np.float32
            )
            history = np.concatenate(
                [history, np.repeat(context[None, :], lookback_steps, axis=0)], axis=1
            )
        sequences.append(history)
    feature_count = len(historical_columns) + len(context_columns)
    if not sequences:
        return np.empty((0, lookback_steps, feature_count), dtype=np.float32)
    return np.stack(sequences).astype(np.float32)


def _period_dict(frame: pd.DataFrame) -> dict[str, str]:
    return {
        "start": pd.Timestamp(frame["timestamp"].min()).isoformat(),
        "end": pd.Timestamp(frame["timestamp"].max()).isoformat(),
    }


def _partition_masks(table, boundaries):
    first = pd.to_datetime(table.target_timestamps.iloc[:, 0], utc=True)
    last = pd.to_datetime(table.target_timestamps.iloc[:, -1], utc=True)
    issue = pd.to_datetime(table.issue_timestamps, utc=True)
    return (
        last <= boundaries.train_end,
        (issue >= boundaries.train_end)
        & (first > boundaries.train_end)
        & (last <= boundaries.validation_end),
        (issue >= boundaries.validation_end)
        & (first > boundaries.validation_end)
        & (last <= boundaries.test_end),
    )


def _persist_forecasts(
    record, table, mask, predictions, experiment_root, *, quantiles=None, lower=None, upper=None
):
    """Persist all scored issue/horizon pairs; previews are only a UI subset."""
    actual = table.targets.loc[mask].to_numpy()
    horizons = actual.shape[1]
    frame = pd.DataFrame(
        {
            "building_id": np.repeat(table.building_ids.loc[mask].to_numpy(), horizons),
            "issue_timestamp": np.repeat(
                table.issue_timestamps.loc[mask].astype(str).to_numpy(), horizons
            ),
            "target_timestamp": table.target_timestamps.loc[mask]
            .astype(str)
            .to_numpy()
            .reshape(-1),
            "horizon_step": np.tile(np.arange(1, horizons + 1), len(actual)),
            "actual": actual.reshape(-1),
            "p50": np.asarray(predictions).reshape(-1),
        }
    )
    if quantiles is not None:
        for q, name in ((0.1, "p10"), (0.9, "p90")):
            frame[name] = quantiles[q].reshape(-1)
    if lower is not None:
        frame["calibrated_lower"] = np.asarray(lower).reshape(-1)
        frame["calibrated_upper"] = np.asarray(upper).reshape(-1)
    path = Path(experiment_root).parent / "predictions" / f"{record.experiment_id}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    record.model_architecture["predictions_path"] = str(path)
    record.model_architecture["scored_pairs"] = len(frame)
    record.model_architecture["evaluation_sample_hash"] = stable_hash(
        frame[
            ["building_id", "issue_timestamp", "target_timestamp", "horizon_step", "actual"]
        ].to_dict("list")
    )
    occupancy = getattr(table, "occupancy_predictions", None)
    if occupancy is not None:
        observed = getattr(table, "observed_occupancy", None)
        if observed is not None:
            occupancy = occupancy.merge(
                observed.rename(columns={"timestamp": "timestamp", "occupancy": "actual"}),
                on=["building_id", "timestamp"],
                how="left",
                validate="many_to_one",
            )
        occupancy_path = path.with_name(record.experiment_id + "-occupancy-features.csv")
        occupancy.to_csv(occupancy_path, index=False)
        record.model_architecture["occupancy_features_path"] = str(occupancy_path)
        record.model_architecture["occupancy_training_protocol"] = (
            "expanding-window refit every 144 issues; strict earlier target cutoff; causal seasonal warmup; frozen complete-training fit for validation/test"
        )


def run_occupancy_experiment(
    *,
    root: str | Path,
    dataset_id: str,
    dataset_version: str,
    building_id: str | None,
    horizon_name: str,
    random_seed: int,
    model_name: str = "seasonal_naive",
    lookback_hours: int = 24,
    experiment_root: str | Path = "artifacts/experiments",
    analysis_period: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate the causal seasonal-naive occupancy stage independently."""

    if horizon_name not in HORIZONS:
        raise DataValidationError(f"Unknown horizon: {horizon_name}")
    sources = load_dataset_directory(root, require_energy=False, building_id=building_id)
    if sources["occupancy"] is None:
        raise DataUnavailableError("No occupancy source files were found")
    occupancy = sources["occupancy"].copy()
    if building_id is not None:
        occupancy = occupancy.loc[occupancy["building_id"].astype(str) == str(building_id)].copy()
    if occupancy.empty:
        raise DataUnavailableError(f"No occupancy observations for building {building_id!r}")
    occupancy = occupancy.sort_values(["building_id", "timestamp"]).reset_index(drop=True)
    if analysis_period is not None:
        occupancy = occupancy.loc[
            occupancy.timestamp.between(
                pd.Timestamp(analysis_period[0]), pd.Timestamp(analysis_period[1])
            )
        ].copy()
    train, validation, test, boundaries = chronological_split(occupancy)
    horizon_steps = HORIZONS[horizon_name].steps
    issue_rows = test.iloc[:-horizon_steps] if len(test) > horizon_steps else test.iloc[0:0]
    if issue_rows.empty:
        raise DataUnavailableError("Occupancy test period is too short for the selected horizon")
    predictions = _occupancy_prediction_table(
        occupancy,
        train_end=pd.Timestamp(train["timestamp"].max()),
        horizon_steps=horizon_steps,
        model_name=model_name,
        lookback_steps=max(1, lookback_hours * 6),
        include_training_issues=False,
        random_seed=random_seed,
    )
    predictions = predictions.loc[
        predictions["issue_timestamp"].isin(pd.to_datetime(issue_rows["timestamp"], utc=True))
    ]
    actual_lookup = occupancy.set_index(["building_id", "timestamp"])["occupancy"]
    actual_by_horizon: list[list[float]] = [[] for _ in range(horizon_steps)]
    predicted_by_horizon: list[list[float]] = [[] for _ in range(horizon_steps)]
    preview: list[dict[str, Any]] = []
    for issue_timestamp, issue_group in predictions.groupby("issue_timestamp", sort=True):
        horizons: list[dict[str, Any]] = []
        for _, forecast_row in issue_group.sort_values("horizon_step").iterrows():
            key = (forecast_row["building_id"], forecast_row["timestamp"])
            if key not in actual_lookup:
                continue
            actual_value = float(actual_lookup.loc[key])
            predicted_value = max(0.0, float(forecast_row["occupancy_pred"]))
            horizon_index = int(forecast_row["horizon_step"]) - 1
            actual_by_horizon[horizon_index].append(actual_value)
            predicted_by_horizon[horizon_index].append(predicted_value)
            horizons.append(
                {
                    "horizon_step": int(forecast_row["horizon_step"]),
                    "timestamp": str(forecast_row["timestamp"]),
                    "actual": actual_value,
                    "predicted": predicted_value,
                }
            )
        if len(preview) < 48 and horizons:
            preview.append({"issue_timestamp": str(issue_timestamp), "horizons": horizons})
    metrics = {
        f"horizon_{index + 1}_{name}": value
        for index, (actual_horizon, predicted_horizon) in enumerate(
            zip(actual_by_horizon, predicted_by_horizon, strict=True)
        )
        for name, value in evaluate_point(actual_horizon, predicted_horizon).items()
    }
    record = ExperimentRecord(
        experiment_id=stable_hash(
            {
                "dataset": dataset_id,
                "building": building_id,
                "model": f"{model_name}_occupancy",
                "horizon": horizon_name,
                "seed": random_seed,
                "version": dataset_version,
                "boundaries": str(boundaries),
                "lookback": lookback_hours,
            }
        ),
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        building_id=building_id,
        train_period=_period_dict(train),
        validation_period=_period_dict(validation),
        test_period=_period_dict(test),
        model_name=f"{model_name}_occupancy",
        model_architecture={
            "family": "seasonal_naive"
            if model_name.lower().replace("-", "_") in {"seasonal_naive", "seasonal", "naive"}
            else "hist_gradient_boosting",
            "seasonal_steps": 144
            if model_name.lower().replace("-", "_") in {"seasonal_naive", "seasonal", "naive"}
            else None,
            "target": "occupancy",
            "forecast_preview": preview,
        },
        hyperparameters={"horizon": horizon_name, "lookback_hours": lookback_hours},
        feature_configuration="occupancy_forecast",
        input_window_steps=max(1, lookback_hours * 6),
        forecast_horizon_steps=horizon_steps,
        random_seed=random_seed,
        corruption_configuration={},
        target_unit="occupancy_count",
        measurement_metadata={
            "target_unit": "occupancy_count",
            "occupancy_model": model_name,
            "occupancy_random_seed": random_seed,
            "source_provenance": occupancy.attrs.get("source_provenance", {}),
        },
        metrics=metrics,
        status="completed",
        data_is_demo=False,
    )
    manager = ExperimentManager(experiment_root)
    scored = predictions.copy()
    scored["actual"] = [
        actual_lookup.get((row.building_id, row.timestamp), np.nan) for row in scored.itertuples()
    ]
    scored = scored.dropna(subset=["actual"]).rename(
        columns={"timestamp": "target_timestamp", "occupancy_pred": "p50"}
    )
    prediction_path = Path(experiment_root).parent / "predictions" / f"{record.experiment_id}.csv"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(prediction_path, index=False)
    record.model_architecture["predictions_path"] = str(prediction_path)
    manager.save(record)
    return record.to_dict()


def _prepare_issue_table(
    *,
    root: str | Path,
    building_id: str | None,
    feature_configuration: FeatureConfiguration,
    horizon_name: str,
    lookback_hours: int,
    energy_config: EnergyMeasurementConfig | None = None,
    occupancy_model_name: str = "seasonal_naive",
    analysis_period: tuple[str, str] | None = None,
    random_seed: int = 42,
    sources: dict[str, pd.DataFrame | None] | None = None,
) -> tuple[Any, pd.DataFrame, Any, int, int]:
    """Load, align and window one experiment without fitting a model.

    ``sources`` lets a caller reuse one loaded building across configurations.
    """

    if sources is None:
        sources = load_dataset_directory(root, energy_config=energy_config, building_id=building_id)
    occupancy_configurations = {
        FeatureConfiguration.HISTORICAL_OCCUPANCY,
        FeatureConfiguration.PREDICTED_OCCUPANCY,
        FeatureConfiguration.ORACLE_OCCUPANCY,
    }
    if sources["occupancy"] is None and feature_configuration in occupancy_configurations:
        raise DataUnavailableError(
            "The requested occupancy-aware configuration has no occupancy source"
        )
    merged = merge_modalities(
        sources["energy"],
        sources["occupancy"],
        sources["weather"],
        sources["calendar"],
        interval="10min",
        energy_config=energy_config,
    )
    merged.attrs["source_provenance"] = sources["energy"].attrs.get("source_provenance", {})
    if building_id is not None:
        merged = merged.loc[merged["building_id"].astype(str) == str(building_id)].copy()
    if merged.empty:
        raise DataUnavailableError(f"No aligned observations for building {building_id!r}")
    if analysis_period is not None:
        merged = merged.loc[
            merged["timestamp"].between(
                pd.Timestamp(analysis_period[0]), pd.Timestamp(analysis_period[1])
            )
        ].copy()
        if merged.empty:
            raise DataUnavailableError("No source observations in the requested analysis period")
    required_modalities = []
    if feature_configuration in {
        FeatureConfiguration.ENERGY_WEATHER_CALENDAR,
        FeatureConfiguration.HISTORICAL_OCCUPANCY,
        FeatureConfiguration.PREDICTED_OCCUPANCY,
        FeatureConfiguration.ORACLE_OCCUPANCY,
    }:
        required_modalities.append(("weather", ("temperature_c", "humidity_pct")))
    if feature_configuration in occupancy_configurations:
        required_modalities.append(("occupancy", ("occupancy",)))
    # Establish overlap before splitting so a four-month weather source is
    # evaluated over those months, rather than carried across missing years.
    for modality, columns in required_modalities:
        if any(column not in merged for column in columns):
            raise DataUnavailableError(
                f"{modality} features are unavailable for this configuration"
            )
        supported = merged.loc[merged[list(columns)].notna().all(axis=1), "timestamp"]
        if supported.empty:
            raise DataUnavailableError(f"No observed {modality} coverage for this building")
        if analysis_period is None:
            merged = merged.loc[
                merged["timestamp"].between(supported.min(), supported.max())
            ].copy()
    merged.attrs["modality_overlap_period"] = _period_dict(merged)
    merged.attrs["calendar_source"] = (
        "institute_source"
        if sources["calendar"] is not None
        else "weekday_proxy_no_institute_calendar"
    )
    energy_column = str(merged.attrs.get("energy_column", "energy_wh"))
    _, _, _, boundaries = chronological_split(
        merged[["timestamp", energy_column]].drop_duplicates()
    )
    observed_occupancy = (
        merged[["building_id", "timestamp", "occupancy"]].copy() if "occupancy" in merged else None
    )
    if observed_occupancy is not None:
        merged["occupancy_observed"] = merged["occupancy"].notna()
    # I-BLEND weather is commonly coarser than the ten-minute grid. Causal
    # carry-forward is applied only after fitting each imputer on the training
    # period; it does not interpolate from future observations.
    imputation_columns = [
        column for column in ("occupancy", "temperature_c", "humidity_pct") if column in merged
    ]
    if imputation_columns:
        merged_attrs = merged.attrs.copy()
        imputed_pieces: list[pd.DataFrame] = []
        for _, group in merged.groupby("building_id", sort=False):
            train_group = group.loc[group["timestamp"] <= boundaries.train_end]
            imputed = group.copy()
            for column in imputation_columns:
                imputer = CausalImputer(
                    columns=[column], max_forward_gap=6 if column == "occupancy" else 3
                )
                imputer.fit(train_group)
                imputed = imputer.transform(imputed)
            imputed_pieces.append(imputed)
        merged = (
            pd.concat(imputed_pieces, ignore_index=True)
            .sort_values(["building_id", "timestamp"])
            .reset_index(drop=True)
        )
        merged.attrs.update(merged_attrs)
    if feature_configuration == FeatureConfiguration.PREDICTED_OCCUPANCY:
        occupancy_predictions = _occupancy_prediction_table(
            merged,
            train_end=pd.Timestamp(boundaries.train_end),
            horizon_steps=HORIZONS[horizon_name].steps,
            model_name=occupancy_model_name,
            lookback_steps=max(1, lookback_hours * 6),
            random_seed=random_seed,
        )
    else:
        occupancy_predictions = None
    merged = build_calendar_features(merged)
    lookback_steps = max(1, lookback_hours * 6)
    horizon_steps = HORIZONS[horizon_name].steps
    table = make_issue_table(
        merged,
        configuration=feature_configuration,
        lookback_steps=lookback_steps,
        horizon_steps=horizon_steps,
        predicted_occupancy=occupancy_predictions,
        energy_column=energy_column,
    )
    table.occupancy_predictions = occupancy_predictions
    table.observed_occupancy = observed_occupancy
    if table.features.empty:
        raise DataUnavailableError("No complete, regular issue windows were available")
    train_mask, validation_mask, test_mask = _partition_masks(table, boundaries)
    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise DataUnavailableError(
            "Too few unbroken stretches of data to train, validate and test. "
            "Choose a shorter forecast or fewer past hours."
        )
    return table, merged, boundaries, lookback_steps, horizon_steps


def spread_sample(frame: pd.DataFrame, rows: int = 64) -> pd.DataFrame:
    """Evenly spaced rows, so a sample covers the whole period and not just its start."""
    positions = np.linspace(0, len(frame) - 1, min(rows, len(frame))).astype(int)
    return frame.iloc[positions]


def run_training_experiment(
    *,
    root: str | Path,
    dataset_id: str,
    dataset_version: str,
    building_id: str | None,
    model_name: str,
    horizon_name: str,
    lookback_hours: int,
    feature_configuration: FeatureConfiguration,
    random_seed: int,
    energy_config: EnergyMeasurementConfig | None = None,
    occupancy_model_name: str = "seasonal_naive",
    experiment_root: str | Path = "artifacts/experiments",
    analysis_period: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Train one direct multi-horizon experiment and persist honest metrics."""

    if horizon_name not in HORIZONS:
        raise DataValidationError(f"Unknown horizon: {horizon_name}")
    table, merged, boundaries, lookback_steps, horizon_steps = _prepare_issue_table(
        root=root,
        building_id=building_id,
        feature_configuration=feature_configuration,
        horizon_name=horizon_name,
        lookback_hours=lookback_hours,
        energy_config=energy_config,
        occupancy_model_name=occupancy_model_name,
        analysis_period=analysis_period,
        random_seed=random_seed,
    )
    energy_column = str(merged.attrs.get("energy_column", "energy_wh"))
    train_mask, validation_mask, test_mask = _partition_masks(table, boundaries)

    model, canonical_model_name = _model_for_name(model_name, random_seed)
    started = time.perf_counter()
    is_sequence_model = canonical_model_name in {"decode_lstm", "gru"}
    normalization = {}
    experiment_identity = stable_hash(
        {
            "dataset": dataset_id,
            "version": dataset_version,
            "building": building_id,
            "model": canonical_model_name,
            "features": feature_configuration.value,
            "seed": random_seed,
            "horizon": horizon_name,
            "lookback": lookback_hours,
            "measurement": energy_config.to_dict() if energy_config else {},
            "occupancy_model": occupancy_model_name,
            "boundaries": str(boundaries),
            "source_fingerprint": merged.attrs.get("source_provenance", {}).get("fingerprint"),
            "protocol": f"coverage-oof-normalized-v2+{CLOCK_PROTOCOL}",
            **_occupancy_identity(feature_configuration, occupancy_model_name, random_seed),
        }
    )
    checkpoint_suffix = "pt" if is_sequence_model else "joblib"
    checkpoint_path = (
        Path(experiment_root).parent
        / "checkpoints"
        / f"{canonical_model_name}-{experiment_identity}.{checkpoint_suffix}"
    )
    if is_sequence_model:
        sequence_features = _issue_table_to_sequences(
            table,
            configuration=feature_configuration,
            energy_column=energy_column,
            lookback_steps=lookback_steps,
        )
        feature_names = [
            *feature_columns_for(feature_configuration, energy_column=energy_column),
            *sorted(column for column in table.features if str(column).startswith("future_")),
        ]
        feature_scaler = TrainOnlyMinMaxScaler().fit(
            pd.DataFrame(
                sequence_features[train_mask.to_numpy()].reshape(-1, len(feature_names)),
                columns=feature_names,
            )
        )
        target_scaler = TrainOnlyMinMaxScaler().fit(table.targets.loc[train_mask])
        sequence_features = (
            feature_scaler.transform(
                pd.DataFrame(
                    sequence_features.reshape(-1, len(feature_names)), columns=feature_names
                )
            )
            .to_numpy()
            .reshape(sequence_features.shape)
            .astype(np.float32)
        )
        scaled_targets = target_scaler.transform(table.targets)
        normalization = {
            "fit_partition": "training_only",
            "features": feature_scaler.state_dict(),
            "targets": target_scaler.state_dict(),
        }
        model.checkpoint_path = checkpoint_path
        fit_started = time.perf_counter()
        model.fit(
            sequence_features[train_mask.to_numpy()],
            scaled_targets.loc[train_mask].to_numpy(),
            validation=(
                sequence_features[validation_mask.to_numpy()],
                scaled_targets.loc[validation_mask].to_numpy(),
            ),
        )
        fit_duration = time.perf_counter() - fit_started
        predictions = model.predict(sequence_features[test_mask.to_numpy()])
        predictions = target_scaler.inverse_transform(
            pd.DataFrame(predictions, columns=table.targets.columns)
        ).to_numpy()
        if checkpoint_path.exists() and hasattr(model, "torch"):
            model.save_checkpoint(checkpoint_path, normalization=normalization)
    else:
        if isinstance(model, LagBaselineForecaster):
            model.feature_columns = list(table.features)
        else:
            model = NormalizedForecaster(
                model, list(table.features.columns), list(table.targets.columns)
            )
        fit_started = time.perf_counter()
        model.fit(
            table.features.loc[train_mask].to_numpy(), table.targets.loc[train_mask].to_numpy()
        )
        fit_duration = time.perf_counter() - fit_started
        predictions = model.predict(table.features.loc[test_mask].to_numpy())
        normalization = (
            model.scaler_metadata()
            if hasattr(model, "scaler_metadata")
            else {"not_applicable": "parameter_free_baseline"}
        )
    actual = table.targets.loc[test_mask].to_numpy()
    metrics: dict[str, float | None] = {}
    for index in range(horizon_steps):
        metrics.update(
            {
                f"horizon_{index + 1}_{name}": value
                for name, value in evaluate_point(actual[:, index], predictions[:, index]).items()
            }
        )
    point_preview = []
    test_issue_timestamps = table.issue_timestamps.loc[test_mask].tolist()
    test_target_timestamps = table.target_timestamps.loc[test_mask].to_numpy()
    for row_index in range(min(48, len(actual))):
        point_preview.append(
            {
                "issue_timestamp": str(test_issue_timestamps[row_index]),
                "horizons": [
                    {
                        "horizon_step": horizon + 1,
                        "timestamp": str(test_target_timestamps[row_index, horizon]),
                        "actual": float(actual[row_index, horizon]),
                        "p50": float(predictions[row_index, horizon]),
                    }
                    for horizon in range(horizon_steps)
                ],
            }
        )
    test_frame = merged.loc[
        (merged["timestamp"] > boundaries.validation_end)
        & (merged["timestamp"] <= boundaries.test_end)
    ]
    if not is_sequence_model:
        import joblib

        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_checkpoint = checkpoint_path.with_suffix(".tmp")
        try:
            joblib.dump(
                {
                    "model": model,
                    "feature_columns": list(table.features.columns),
                    "reference_features": table.features.loc[test_mask].head(1),
                    "explanation_features": spread_sample(table.features.loc[test_mask]),
                    "explanation_targets": spread_sample(table.targets.loc[test_mask]),
                    "normalization": normalization,
                },
                temporary_checkpoint,
            )
            joblib.load(temporary_checkpoint)  # Verify genuine loadability before publishing.
            temporary_checkpoint.replace(checkpoint_path)
        except Exception:
            temporary_checkpoint.unlink(missing_ok=True)
            raise
    model_architecture = {
        "family": "pytorch_sequence" if is_sequence_model else "sklearn_direct",
        "one_estimator_per_horizon": not is_sequence_model,
        "sklearn_version": None if is_sequence_model else version("scikit-learn"),
        "feature_columns": list(table.features.columns),
        "forecast_preview": point_preview,
        "normalization": normalization,
        "total_model_workflow_seconds": time.perf_counter() - started,
        "modality_overlap_period": merged.attrs.get("modality_overlap_period"),
        "calendar_source": merged.attrs.get("calendar_source"),
    }
    if is_sequence_model:
        model_architecture.update(
            {
                "cell": model.cell,
                "hidden_size": model.hidden_size,
                "dense_units": model.dense_units,
                "optimizer": "RMSprop",
                "validation_checkpoint_selection": True,
                "training_history": model.history,
                "reproduction_note": (
                    "DECODE-style architecture; exact reproduction is not claimed where "
                    "window construction and unspecified preprocessing differ from the paper."
                ),
            }
        )
    hyperparameters: dict[str, Any] = {
        "lookback_hours": lookback_hours,
        "horizon": horizon_name,
    }
    if is_sequence_model:
        hyperparameters.update(
            {
                "hidden_size": model.hidden_size,
                "cell": model.cell,
                "dense_units": model.dense_units,
                "epochs": getattr(model, "epochs", None),
                "batch_size": getattr(model, "batch_size", None),
                "learning_rate": getattr(model, "learning_rate", None),
                "patience": getattr(model, "patience", None),
                "seed": getattr(model, "seed", random_seed),
            }
        )
    record = ExperimentRecord(
        experiment_id=experiment_identity,
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        building_id=building_id,
        train_period=_period_dict(merged.loc[merged["timestamp"] <= boundaries.train_end]),
        validation_period=_period_dict(
            merged.loc[
                (merged["timestamp"] > boundaries.train_end)
                & (merged["timestamp"] <= boundaries.validation_end)
            ]
        ),
        test_period=_period_dict(test_frame),
        model_name=canonical_model_name,
        model_architecture=model_architecture,
        hyperparameters=hyperparameters,
        feature_configuration=feature_configuration.value,
        input_window_steps=lookback_steps,
        forecast_horizon_steps=horizon_steps,
        random_seed=random_seed,
        corruption_configuration={},
        target_unit=str(merged.attrs.get("energy_target_unit", "Wh")),
        measurement_metadata={
            "energy_column": energy_column,
            "energy_measurement_config": merged.attrs.get("energy_measurement_config", {}),
            "energy_conversion_summary": merged.attrs.get("energy_conversion_summary", {}),
            "occupancy_model": occupancy_model_name,
            "source_provenance": merged.attrs.get("source_provenance", {}),
            "processed_interval_minutes": 10,
        },
        metrics=metrics,
        training_duration_seconds=fit_duration,
        checkpoint_path=str(checkpoint_path) if checkpoint_path else None,
        status="completed",
        data_is_demo=False,
    )
    manager = ExperimentManager(experiment_root)
    _persist_forecasts(record, table, test_mask, predictions, experiment_root)
    manager.save(record)
    return record.to_dict()


def run_probabilistic_experiment(
    *,
    root: str | Path,
    dataset_id: str,
    dataset_version: str,
    building_id: str | None,
    horizon_name: str,
    lookback_hours: int,
    feature_configuration: FeatureConfiguration,
    random_seed: int,
    energy_config: EnergyMeasurementConfig | None = None,
    occupancy_model_name: str = "seasonal_naive",
    experiment_root: str | Path = "artifacts/experiments",
    analysis_period: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Train quantile models, calibrate on validation, and score untouched test data."""

    if horizon_name not in HORIZONS:
        raise DataValidationError(f"Unknown horizon: {horizon_name}")
    table, merged, boundaries, lookback_steps, horizon_steps = _prepare_issue_table(
        root=root,
        building_id=building_id,
        feature_configuration=feature_configuration,
        horizon_name=horizon_name,
        lookback_hours=lookback_hours,
        energy_config=energy_config,
        occupancy_model_name=occupancy_model_name,
        analysis_period=analysis_period,
        random_seed=random_seed,
    )
    train_mask, validation_mask, test_mask = _partition_masks(table, boundaries)
    model = QuantileDirectForecaster(random_state=random_seed)
    started = time.perf_counter()
    model.fit(table.features.loc[train_mask].to_numpy(), table.targets.loc[train_mask].to_numpy())
    validation_prediction = model.predict(table.features.loc[validation_mask].to_numpy())
    test_prediction = model.predict(table.features.loc[test_mask].to_numpy())
    calibrated_lower: list[np.ndarray] = []
    calibrated_upper: list[np.ndarray] = []
    calibration_adjustments: list[float] = []
    metrics: dict[str, float | None] = {}
    for horizon in range(horizon_steps):
        calibrator = ConformalIntervalCalibrator(coverage_level=0.80).fit(
            table.targets.loc[validation_mask].to_numpy()[:, horizon],
            validation_prediction[0.1][:, horizon],
            validation_prediction[0.9][:, horizon],
        )
        lower, upper = calibrator.transform(
            test_prediction[0.1][:, horizon], test_prediction[0.9][:, horizon]
        )
        calibrated_lower.append(lower)
        calibrated_upper.append(upper)
        calibration_adjustments.append(float(calibrator.adjustment_ or 0.0))
        metrics.update(
            {
                f"horizon_{horizon + 1}_{name}": value
                for name, value in evaluate_probabilistic(
                    table.targets.loc[test_mask].to_numpy()[:, horizon],
                    lower,
                    test_prediction[0.5][:, horizon],
                    upper,
                ).items()
            }
        )
        # Pinball losses evaluate the fitted quantiles, not expanded bounds.
        raw_metrics = evaluate_probabilistic(
            table.targets.loc[test_mask].to_numpy()[:, horizon],
            test_prediction[0.1][:, horizon],
            test_prediction[0.5][:, horizon],
            test_prediction[0.9][:, horizon],
        )
        for key, value in raw_metrics.items():
            if key.startswith("pinball_"):
                metrics[f"horizon_{horizon + 1}_{key}"] = value
        metrics.update(
            {
                f"horizon_{horizon + 1}_p50_{key}": value
                for key, value in evaluate_point(
                    table.targets.loc[test_mask].to_numpy()[:, horizon],
                    test_prediction[0.5][:, horizon],
                ).items()
            }
        )
    probabilistic_preview = []
    test_issue_timestamps = table.issue_timestamps.loc[test_mask].tolist()
    test_target_timestamps = table.target_timestamps.loc[test_mask].to_numpy()
    test_actual = table.targets.loc[test_mask].to_numpy()
    for row_index in range(min(48, len(test_actual))):
        probabilistic_preview.append(
            {
                "issue_timestamp": str(test_issue_timestamps[row_index]),
                "horizons": [
                    {
                        "horizon_step": horizon + 1,
                        "timestamp": str(test_target_timestamps[row_index, horizon]),
                        "actual": float(test_actual[row_index, horizon]),
                        "p10": float(test_prediction[0.1][row_index, horizon]),
                        "p50": float(test_prediction[0.5][row_index, horizon]),
                        "p90": float(test_prediction[0.9][row_index, horizon]),
                        "calibrated_lower": float(calibrated_lower[horizon][row_index]),
                        "calibrated_upper": float(calibrated_upper[horizon][row_index]),
                    }
                    for horizon in range(horizon_steps)
                ],
            }
        )
    record = ExperimentRecord(
        experiment_id=stable_hash(
            {
                "dataset": dataset_id,
                "building": building_id,
                "model": "quantile_direct_conformal",
                "horizon": horizon_name,
                "features": feature_configuration.value,
                "seed": random_seed,
                "version": dataset_version,
                "lookback": lookback_hours,
                "measurement": energy_config.to_dict() if energy_config else {},
                "source_fingerprint": merged.attrs.get("source_provenance", {}).get("fingerprint"),
                "protocol": f"quantile-raw-calibrated-v3+{CLOCK_PROTOCOL}",
                "backend": model.backend,
                "occupancy_model": occupancy_model_name,
                **_occupancy_identity(feature_configuration, occupancy_model_name, random_seed),
                "boundaries": str(boundaries),
            }
        ),
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        building_id=building_id,
        train_period=_period_dict(merged.loc[merged["timestamp"] <= boundaries.train_end]),
        validation_period=_period_dict(
            merged.loc[
                (merged["timestamp"] > boundaries.train_end)
                & (merged["timestamp"] <= boundaries.validation_end)
            ]
        ),
        test_period=_period_dict(
            merged.loc[
                (merged["timestamp"] > boundaries.validation_end)
                & (merged["timestamp"] <= boundaries.test_end)
            ]
        ),
        model_name="quantile_direct_conformal",
        model_architecture={
            "family": "quantile_regression",
            "backend": model.backend,
            "quantiles": [0.1, 0.5, 0.9],
            "calibration": "split_conformal_on_validation_only",
            "calibration_adjustments": calibration_adjustments,
            "forecast_preview": probabilistic_preview,
        },
        hyperparameters={"lookback_hours": lookback_hours, "horizon": horizon_name},
        feature_configuration=feature_configuration.value,
        input_window_steps=lookback_steps,
        forecast_horizon_steps=horizon_steps,
        random_seed=random_seed,
        corruption_configuration={},
        target_unit=str(merged.attrs.get("energy_target_unit", "Wh")),
        measurement_metadata={
            "energy_column": str(merged.attrs.get("energy_column", "energy_wh")),
            "energy_measurement_config": merged.attrs.get("energy_measurement_config", {}),
            "energy_conversion_summary": merged.attrs.get("energy_conversion_summary", {}),
            "occupancy_model": occupancy_model_name,
            "source_provenance": merged.attrs.get("source_provenance", {}),
            "processed_interval_minutes": 10,
        },
        metrics=metrics,
        training_duration_seconds=time.perf_counter() - started,
        status="completed",
        data_is_demo=False,
    )
    manager = ExperimentManager(experiment_root)
    _persist_forecasts(
        record,
        table,
        test_mask,
        test_prediction[0.5],
        experiment_root,
        quantiles=test_prediction,
        lower=np.column_stack(calibrated_lower),
        upper=np.column_stack(calibrated_upper),
    )
    import joblib

    checkpoint = Path(experiment_root).parent / "checkpoints" / f"{record.experiment_id}.joblib"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".tmp")
    joblib.dump(
        {
            "model": model,
            "calibration_adjustments": calibration_adjustments,
            "feature_columns": list(table.features),
        },
        temporary,
    )
    joblib.load(temporary)
    temporary.replace(checkpoint)
    record.checkpoint_path = str(checkpoint)
    manager.save(record)
    return record.to_dict()


def _causal_impute_by_building(
    corrupted: pd.DataFrame,
    clean_train: pd.DataFrame,
    *,
    strategy: ImputationStrategy,
) -> pd.DataFrame:
    if "building_id" not in corrupted:
        return impute_frame(
            corrupted,
            strategy=strategy,
            training_frame=clean_train,
        )
    pieces: list[pd.DataFrame] = []
    for building_id, group in corrupted.groupby("building_id", sort=False):
        train_group = clean_train.loc[clean_train["building_id"] == building_id]
        pieces.append(
            impute_frame(
                group,
                strategy=strategy,
                training_frame=train_group,
            )
        )
    return (
        pd.concat(pieces, ignore_index=True)
        .sort_values(["building_id", "timestamp"])
        .reset_index(drop=True)
    )


def run_robustness_experiment(
    *,
    root: str | Path,
    dataset_id: str,
    dataset_version: str,
    building_id: str | None,
    model_name: str,
    horizon_name: str,
    lookback_hours: int,
    feature_configuration: FeatureConfiguration,
    corruption: CorruptionConfig,
    imputation_strategy: ImputationStrategy,
    random_seed: int,
    energy_config: EnergyMeasurementConfig | None = None,
    occupancy_model_name: str = "seasonal_naive",
    experiment_root: str | Path = "artifacts/experiments",
    analysis_period: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Score clean and corrupted data on the same leakage-safe test period."""

    uses_occupancy = feature_configuration in {
        FeatureConfiguration.PREDICTED_OCCUPANCY,
        FeatureConfiguration.HISTORICAL_OCCUPANCY,
    }
    uses_weather = feature_configuration in {
        FeatureConfiguration.ENERGY_WEATHER_CALENDAR,
        FeatureConfiguration.PREDICTED_OCCUPANCY,
        FeatureConfiguration.HISTORICAL_OCCUPANCY,
    }
    if (
        corruption.occupancy_missing_percent or corruption.occupancy_noise_std
    ) and not uses_occupancy:
        raise DataValidationError(
            "Occupancy corruption requires occupancy features actually used by the model"
        )
    if corruption.weather_missing_percent and not uses_weather:
        raise DataValidationError(
            "Weather corruption requires weather features actually used by the model"
        )
    if feature_configuration == FeatureConfiguration.ORACLE_OCCUPANCY:
        raise DataValidationError(
            "Robustness requires an operational configuration, not oracle occupancy"
        )
    if corruption.outage_hours and any(
        (column == "occupancy" and not uses_occupancy)
        or (column in {"temperature_c", "humidity_pct"} and not uses_weather)
        for column in corruption.outage_column_groups
    ):
        raise DataValidationError("Outage columns must be features used by the model")

    table, merged, boundaries, lookback_steps, horizon_steps = _prepare_issue_table(
        root=root,
        building_id=building_id,
        feature_configuration=feature_configuration,
        horizon_name=horizon_name,
        lookback_hours=lookback_hours,
        energy_config=energy_config,
        occupancy_model_name=occupancy_model_name,
        analysis_period=analysis_period,
        random_seed=random_seed,
    )
    clean_train = merged.loc[merged["timestamp"] <= boundaries.train_end].copy()
    # Select outages within the evaluated period, preserving training/validation.
    corrupted_frame = (
        pd.concat(
            [
                merged.loc[merged["timestamp"] <= boundaries.validation_end],
                corrupt_frame(
                    merged.loc[merged["timestamp"] > boundaries.validation_end].reset_index(
                        drop=True
                    ),
                    corruption,
                ),
            ],
            ignore_index=True,
        )
        .sort_values(["building_id", "timestamp"])
        .reset_index(drop=True)
    )
    sensor_columns = [c for c in ("occupancy", "temperature_c", "humidity_pct") if c in merged]
    raw_clean = merged.set_index(["building_id", "timestamp"])[sensor_columns]
    raw_corrupted = corrupted_frame.set_index(["building_id", "timestamp"])[sensor_columns].reindex(
        raw_clean.index
    )
    changed = raw_clean.ne(raw_corrupted) & ~(raw_clean.isna() & raw_corrupted.isna())
    evaluated = raw_clean.index.get_level_values("timestamp") > boundaries.validation_end
    sensor_exposure = {c: int(changed.loc[evaluated, c].sum()) for c in sensor_columns}
    corrupted_frame = _causal_impute_by_building(
        corrupted_frame,
        clean_train,
        strategy=imputation_strategy,
    )
    # Retain the exact permitted fitting/validation history for learned occupancy.
    unchanged_history = corrupted_frame["timestamp"] <= boundaries.validation_end
    corrupted_frame.loc[unchanged_history, sensor_columns] = merged.loc[
        merged["timestamp"] <= boundaries.validation_end, sensor_columns
    ].to_numpy()
    corrupted_frame = build_calendar_features(corrupted_frame)
    corrupted_energy_column = str(merged.attrs.get("energy_column", "energy_wh"))
    corrupted_occupancy_predictions = None
    if feature_configuration in {
        FeatureConfiguration.PREDICTED_OCCUPANCY,
        FeatureConfiguration.ORACLE_OCCUPANCY,
    }:
        corrupted_occupancy_predictions = _occupancy_prediction_table(
            corrupted_frame,
            train_end=pd.Timestamp(boundaries.train_end),
            horizon_steps=horizon_steps,
            model_name=occupancy_model_name,
            lookback_steps=lookback_steps,
            include_training_issues=False,
            random_seed=random_seed,
        )
    corrupted_table = make_issue_table(
        corrupted_frame,
        configuration=feature_configuration,
        lookback_steps=lookback_steps,
        horizon_steps=horizon_steps,
        predicted_occupancy=corrupted_occupancy_predictions,
        energy_column=corrupted_energy_column,
    )
    train_mask, _, clean_test_mask = _partition_masks(table, boundaries)
    _, _, corrupted_test_mask = _partition_masks(corrupted_table, boundaries)
    clean_keys = pd.MultiIndex.from_arrays([table.building_ids, table.issue_timestamps])
    corrupted_keys = pd.MultiIndex.from_arrays(
        [corrupted_table.building_ids, corrupted_table.issue_timestamps]
    )
    shared = clean_keys[clean_test_mask].intersection(corrupted_keys[corrupted_test_mask])
    clean_test_mask &= clean_keys.isin(shared)
    corrupted_test_mask &= corrupted_keys.isin(shared)
    if not clean_test_mask.any():
        raise DataUnavailableError("Corruption removed every common test window")
    model, canonical_model_name = _model_for_name(model_name, random_seed)
    if canonical_model_name in {"decode_lstm", "gru"}:
        raise DataValidationError("Robustness currently supports tabular models only")
    model = NormalizedForecaster(model, list(table.features), list(table.targets))
    model.fit(table.features.loc[train_mask].to_numpy(), table.targets.loc[train_mask].to_numpy())
    clean_prediction = model.predict(table.features.loc[clean_test_mask].to_numpy())
    clean_actual = table.targets.loc[clean_test_mask].to_numpy()
    clean_metrics = {
        f"horizon_{index + 1}_{name}": value
        for index in range(horizon_steps)
        for name, value in evaluate_point(
            clean_actual[:, index], clean_prediction[:, index]
        ).items()
    }

    if not corrupted_test_mask.any():
        raise DataUnavailableError("Corruption removed every complete test window")
    corrupted_prediction = model.predict(
        corrupted_table.features.loc[corrupted_test_mask].to_numpy()
    )
    clean_features = table.features.loc[clean_test_mask].to_numpy()
    corrupted_features = corrupted_table.features.loc[corrupted_test_mask].to_numpy()
    changed_features = ~np.isclose(clean_features, corrupted_features, equal_nan=True)
    realized_exposure = {
        "changed_test_sensor_cells": sensor_exposure,
        "matched_test_issues": int(clean_test_mask.sum()),
        "matched_test_targets": int(clean_test_mask.sum()) * horizon_steps,
        "changed_model_feature_cells": int(changed_features.sum()),
        "affected_test_issues": int(changed_features.any(axis=1).sum()),
        "affected_test_issue_percent": float(changed_features.any(axis=1).mean() * 100),
        "test_robustness_exposure": bool(changed_features.any()),
    }
    corrupted_actual = corrupted_table.targets.loc[corrupted_test_mask].to_numpy()
    corrupted_metrics = {
        f"horizon_{index + 1}_{name}": value
        for index in range(horizon_steps)
        for name, value in evaluate_point(
            corrupted_actual[:, index], corrupted_prediction[:, index]
        ).items()
    }
    metrics = {f"clean_{key}": value for key, value in clean_metrics.items()}
    metrics.update({f"corrupted_{key}": value for key, value in corrupted_metrics.items()})
    for index in range(horizon_steps):
        clean_error = clean_metrics.get(f"horizon_{index + 1}_mae")
        corrupted_error = corrupted_metrics.get(f"horizon_{index + 1}_mae")
        metrics[f"horizon_{index + 1}_mae_degradation_percent"] = degradation_percent(
            clean_error, corrupted_error
        )
    record = ExperimentRecord(
        experiment_id=stable_hash(
            {
                "dataset": dataset_id,
                "building": building_id,
                "model": canonical_model_name,
                "robustness": corruption.to_dict(),
                "imputation": imputation_strategy.value,
                "features": feature_configuration.value,
                "horizon": horizon_name,
                "lookback": lookback_hours,
                "version": dataset_version,
                "seed": random_seed,
                "measurement": energy_config.to_dict() if energy_config else {},
                "protocol": f"robustness-v3+{CLOCK_PROTOCOL}",
                "occupancy_model": occupancy_model_name,
                **_occupancy_identity(feature_configuration, occupancy_model_name, random_seed),
                "boundaries": str(boundaries),
                "analysis_period": analysis_period,
            }
        ),
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        building_id=building_id,
        train_period=_period_dict(clean_train),
        validation_period=_period_dict(
            merged.loc[
                (merged["timestamp"] > boundaries.train_end)
                & (merged["timestamp"] <= boundaries.validation_end)
            ]
        ),
        test_period=_period_dict(
            merged.loc[
                (merged["timestamp"] > boundaries.validation_end)
                & (merged["timestamp"] <= boundaries.test_end)
            ]
        ),
        model_name=f"robustness_{canonical_model_name}",
        model_architecture={
            "family": "clean_model_scored_on_corruption",
            "normalization": model.scaler_metadata(),
        },
        hyperparameters={"lookback_hours": lookback_hours, "horizon": horizon_name},
        feature_configuration=feature_configuration.value,
        input_window_steps=lookback_steps,
        forecast_horizon_steps=horizon_steps,
        random_seed=random_seed,
        corruption_configuration={
            **corruption.to_dict(),
            "imputation_strategy": imputation_strategy.value,
            "clean_test_rows": int(clean_test_mask.sum()),
            "corrupted_test_rows": int(corrupted_test_mask.sum()),
            "realized_exposure": realized_exposure,
        },
        target_unit=str(merged.attrs.get("energy_target_unit", "Wh")),
        measurement_metadata={
            "energy_column": str(merged.attrs.get("energy_column", "energy_wh")),
            "energy_measurement_config": merged.attrs.get("energy_measurement_config", {}),
            "energy_conversion_summary": merged.attrs.get("energy_conversion_summary", {}),
            "occupancy_model": occupancy_model_name,
            "source_provenance": merged.attrs.get("source_provenance", {}),
            "processed_interval_minutes": 10,
        },
        metrics=metrics,
        status="completed",
        data_is_demo=False,
    )
    manager = ExperimentManager(experiment_root)
    _persist_forecasts(record, table, clean_test_mask, clean_prediction, experiment_root)
    clean_path = Path(record.model_architecture["predictions_path"])
    clean_path = clean_path.replace(clean_path.with_name(clean_path.stem + "-clean.csv"))
    _persist_forecasts(
        record, corrupted_table, corrupted_test_mask, corrupted_prediction, experiment_root
    )
    record.model_architecture["clean_predictions_path"] = str(clean_path)
    import joblib

    clean_identity = stable_hash(
        {
            "dataset": dataset_id,
            "version": dataset_version,
            "building": building_id,
            "model": canonical_model_name,
            "seed": random_seed,
            "features": feature_configuration.value,
            "horizon": horizon_name,
            "lookback": lookback_hours,
            "boundaries": str(boundaries),
            "measurement": energy_config.to_dict() if energy_config else {},
            "occupancy_model": occupancy_model_name,
            **_occupancy_identity(feature_configuration, occupancy_model_name, random_seed),
        }
    )
    checkpoint = (
        Path(experiment_root).parent / "checkpoints" / f"robustness-clean-{clean_identity}.joblib"
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():
        temporary = checkpoint.with_suffix(f".{uuid4().hex}.tmp")
        joblib.dump(
            {
                "model": model,
                "feature_columns": list(table.features),
                "reference_features": table.features.loc[clean_test_mask].head(1),
                "explanation_features": table.features.loc[clean_test_mask].head(64),
                "explanation_targets": table.targets.loc[clean_test_mask].head(64),
            },
            temporary,
        )
        joblib.load(temporary)
        temporary.replace(checkpoint)
    record.checkpoint_path = str(checkpoint)
    record.model_architecture["clean_model_identity"] = clean_identity
    manager.save(record)
    return record.to_dict()


def run_transfer_experiment(
    *,
    root: str | Path,
    dataset_id: str,
    dataset_version: str,
    target_building: str,
    model_name: str,
    horizon_name: str,
    lookback_hours: int,
    feature_configuration: FeatureConfiguration,
    adaptation_days: tuple[int, ...],
    random_seed: int,
    energy_config: EnergyMeasurementConfig | None = None,
    occupancy_model_name: str = "seasonal_naive",
    experiment_root: str | Path = "artifacts/experiments",
    analysis_period: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """One LOBO fold; every setting uses the identical strictly later test set.

    Zero-shot excludes labelled target examples from model fitting; historical
    target context is allowed at inference. Few-shot is a pooled refit with a
    target adaptation window immediately before a fixed evaluation boundary.
    """
    if feature_configuration == FeatureConfiguration.ORACLE_OCCUPANCY:
        raise DataValidationError("Oracle occupancy is not operational transfer")
    if occupancy_model_name != "seasonal_naive" and feature_configuration in {
        FeatureConfiguration.PREDICTED_OCCUPANCY,
        FeatureConfiguration.HISTORICAL_OCCUPANCY,
    }:
        raise DataValidationError(
            "Transfer occupancy currently supports parameter-free seasonal_naive only; learned occupancy must be fitted on source buildings within each fold"
        )
    started = time.perf_counter()
    table, merged, _, lookback_steps, horizon_steps = _prepare_issue_table(
        root=root,
        building_id=None,
        feature_configuration=feature_configuration,
        horizon_name=horizon_name,
        lookback_hours=lookback_hours,
        energy_config=energy_config,
        occupancy_model_name=occupancy_model_name,
        analysis_period=analysis_period,
        random_seed=random_seed,
    )
    first = pd.to_datetime(table.target_timestamps.iloc[:, 0], utc=True)
    last = pd.to_datetime(table.target_timestamps.iloc[:, -1], utc=True)
    issue = pd.to_datetime(table.issue_timestamps, utc=True)
    target_rows = table.building_ids.astype(str) == str(target_building)
    target_frame = merged.loc[
        merged["building_id"].astype(str) == str(target_building)
    ].sort_values("timestamp")
    if target_frame.empty:
        raise DataUnavailableError(f"Target building not found: {target_building}")
    cutoff = pd.Timestamp(target_frame["timestamp"].iloc[int(len(target_frame) * 0.85)])
    source_train = (~target_rows) & (last <= cutoff)
    evaluation = target_rows & (issue >= cutoff) & (first > cutoff)
    if not source_train.any() or not evaluation.any():
        raise DataUnavailableError("Insufficient temporally disjoint LOBO windows")
    source_buildings = sorted(table.building_ids.loc[source_train].unique().tolist())

    def fitted(mask):
        base, name = _model_for_name(model_name, random_seed)
        if name in {"decode_lstm", "gru"}:
            raise DataValidationError(
                "Transfer pooled refits currently support tabular models only"
            )
        model = NormalizedForecaster(base, list(table.features), list(table.targets))
        model.fit(table.features.loc[mask].to_numpy(), table.targets.loc[mask].to_numpy())
        return model, name

    model, canonical_name = fitted(source_train)
    actual = table.targets.loc[evaluation].to_numpy()
    zero = model.predict(table.features.loc[evaluation].to_numpy())
    rows = []
    for h in range(horizon_steps):
        rows.append(
            {
                "source_building": "+".join(source_buildings),
                "source_buildings": source_buildings,
                "target_building": target_building,
                "setting": "zero_shot",
                "days": 0,
                "horizon_step": h + 1,
                "evaluation_start": str(first.loc[evaluation].min()),
                "evaluation_end": str(last.loc[evaluation].max()),
                "source_training_end": str(last.loc[source_train].max()),
                **evaluate_point(actual[:, h], zero[:, h]),
            }
        )
    skipped = []
    for days in adaptation_days:
        if days <= 0:
            raise DataValidationError("Adaptation days must be positive")
        adaptation_start = cutoff - pd.Timedelta(days=days)
        if target_frame["timestamp"].min() > adaptation_start:
            skipped.append(
                {
                    "days": days,
                    "reason": "insufficient target history before fixed evaluation start",
                }
            )
            continue
        history_start = issue - pd.Timedelta(minutes=(lookback_steps - 1) * 10)
        adaptation = target_rows & (first >= adaptation_start) & (last <= cutoff)
        if not adaptation.any():
            skipped.append({"days": days, "reason": "no complete adaptation windows"})
            continue
        fit_started = time.perf_counter()
        adapted, _ = fitted(source_train | adaptation)
        duration = time.perf_counter() - fit_started
        prediction = adapted.predict(table.features.loc[evaluation].to_numpy())
        for h in range(horizon_steps):
            metric = evaluate_point(actual[:, h], prediction[:, h])
            zero_mae = rows[h]["mae"]
            rows.append(
                {
                    "source_building": "+".join(source_buildings),
                    "source_buildings": source_buildings,
                    "target_building": target_building,
                    "setting": "few_shot",
                    "days": days,
                    "horizon_step": h + 1,
                    "adaptation_start": str(adaptation_start),
                    "adaptation_label_start": str(first.loc[adaptation].min()),
                    "historical_context_start": str(history_start.loc[adaptation].min()),
                    "label_budget_semantics": "Labelled target windows lie inside the day budget; earlier historical inference context is permitted",
                    "adaptation_end": str(last.loc[adaptation].max()),
                    "adaptation_duration_seconds": duration,
                    "adaptation_windows": int(adaptation.sum()),
                    "evaluation_start": str(first.loc[evaluation].min()),
                    "evaluation_end": str(last.loc[evaluation].max()),
                    "source_training_end": str(last.loc[source_train].max()),
                    "mae_improvement_percent": None
                    if not zero_mae
                    else (zero_mae - metric["mae"]) / zero_mae * 100,
                    **metric,
                }
            )
    identity = stable_hash(
        {
            "dataset": dataset_id,
            "version": dataset_version,
            "target": target_building,
            "model": canonical_name,
            "features": feature_configuration.value,
            "seed": random_seed,
            "horizon": horizon_name,
            "lookback": lookback_hours,
            "days": adaptation_days,
            "measurement": energy_config.to_dict() if energy_config else {},
            "cutoff": str(cutoff),
            "protocol": f"lobo-v2+{CLOCK_PROTOCOL}",
            "analysis_period": analysis_period,
        }
    )
    matrix = transferability_matrix(
        [r for r in rows if r["setting"] == "zero_shot" and r["horizon_step"] == 1], metric="mae"
    )
    record = ExperimentRecord(
        experiment_id=identity,
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        building_id=target_building,
        train_period={"end": str(last.loc[source_train].max())},
        validation_period={},
        test_period={
            "start": str(first.loc[evaluation].min()),
            "end": str(last.loc[evaluation].max()),
        },
        model_name=f"transfer_{canonical_name}",
        model_architecture={
            "family": "pooled_leave_one_building_out",
            "transfer_suite_id": stable_hash(
                {
                    "dataset": dataset_id,
                    "version": dataset_version,
                    "model": canonical_name,
                    "features": feature_configuration.value,
                    "seed": random_seed,
                    "horizon": horizon_name,
                    "lookback": lookback_hours,
                    "days": adaptation_days,
                    "measurement": energy_config.to_dict() if energy_config else {},
                    "protocol": f"lobo-v2+{CLOCK_PROTOCOL}",
                    "analysis_period": analysis_period,
                }
            ),
            "fold_id": target_building,
            "source_buildings": source_buildings,
            "target_building": target_building,
            "zero_shot_definition": "No labelled target examples in fitting; historical target inference context permitted",
            "adaptation_method": "pooled source-plus-target refit",
            "transfer_rows": rows,
            "skipped_adaptations": skipped,
            "transferability_matrix": matrix.to_dict(),
            "normalization": model.scaler_metadata(),
        },
        hyperparameters={
            "lookback_hours": lookback_hours,
            "horizon": horizon_name,
            "adaptation_days": list(adaptation_days),
        },
        feature_configuration=feature_configuration.value,
        input_window_steps=lookback_steps,
        forecast_horizon_steps=horizon_steps,
        random_seed=random_seed,
        corruption_configuration={},
        target_unit=str(merged.attrs.get("energy_target_unit", "Wh")),
        measurement_metadata={
            "energy_measurement_config": energy_config.to_dict() if energy_config else {},
            "processed_interval_minutes": 10,
            "source_provenance": merged.attrs.get("source_provenance", {}),
        },
        metrics={"zero_shot_mae": rows[0]["mae"], "zero_shot_rmse": rows[0]["rmse"]},
        training_duration_seconds=time.perf_counter() - started,
        status="completed",
        data_is_demo=False,
    )
    manager = ExperimentManager(experiment_root)
    _persist_forecasts(record, table, evaluation, zero, experiment_root)
    manager.save(record)
    return {**record.to_dict(), "transfer_rows": rows, "transferability_matrix": matrix.to_dict()}


def run_leave_one_building_out_suite(*, expected_buildings: int = 7, **kwargs) -> dict[str, Any]:
    """Persist every completed fold independently; never invent missing folds."""
    on_completed = kwargs.pop("on_completed", None)
    sources = load_dataset_directory(kwargs["root"], energy_config=kwargs.get("energy_config"))
    buildings = sorted(sources["energy"]["building_id"].astype(str).unique())
    if len(buildings) != expected_buildings:
        raise DataUnavailableError(
            f"LOBO expected {expected_buildings} buildings, found {len(buildings)}: {buildings}"
        )
    manifest = {
        "protocol": "leave_one_building_out",
        "planned_folds": buildings,
        "completed_folds": [],
        "failures": [],
        "transfer_rows": [],
    }
    destination = (
        Path(kwargs.get("experiment_root", "artifacts/experiments")).parent
        / "reports"
        / "lobo-suite.json"
    )
    for target in buildings:
        try:
            result = run_transfer_experiment(target_building=target, **kwargs)
            if result.get("status") != "completed":
                raise DataValidationError("Fold did not complete")
            if len(result["model_architecture"]["source_buildings"]) != expected_buildings - 1:
                raise DataUnavailableError(
                    "Fold lacks complete windows from every required source building"
                )
            manifest["suite_id"] = result["model_architecture"]["transfer_suite_id"]
            manifest["transfer_rows"].extend(result["transfer_rows"])
            if on_completed:
                on_completed(result)
            manifest["completed_folds"].append(
                {
                    "fold_id": target,
                    "experiment_id": result["experiment_id"],
                    "source_buildings": result["model_architecture"]["source_buildings"],
                }
            )
        except Exception as exc:
            manifest["failures"].append({"fold_id": target, "error": str(exc)})
        from campus_forecast.utils import json_dump

        json_dump(manifest, destination)
    manifest["completed_count"] = len(manifest["completed_folds"])
    manifest["transferability_matrix"] = (
        transferability_matrix(
            [
                row
                for row in manifest["transfer_rows"]
                if row["setting"] == "zero_shot" and row["horizon_step"] == 1
            ],
            metric="mae",
        ).to_dict()
        if manifest["transfer_rows"]
        else {}
    )
    manifest["status"] = "completed" if not manifest["failures"] else "partial_failure"
    json_dump(manifest, destination)
    if manifest.get("suite_id"):
        json_dump(manifest, destination.with_name(f"lobo-suite-{manifest['suite_id']}.json"))
    return manifest
