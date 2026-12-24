"""Resumable research orchestration. Real-data provenance is a hard gate."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from campus_forecast.data.audit import audit_directory
from campus_forecast.data.loader import discover_files, merge_modalities
from campus_forecast.data.provenance import source_provenance
from campus_forecast.evaluation.explainability import explain_checkpoint
from campus_forecast.evaluation.robustness import CorruptionConfig
from campus_forecast.evaluation.statistics import (
    forecast_confidence_intervals,
    paired_block_comparison,
    seed_summary,
)
from campus_forecast.exceptions import DataUnavailableError
from campus_forecast.reporting import generate_html_report
from campus_forecast.schema import (
    EnergyMeasurementConfig,
    FeatureConfiguration,
    ImputationStrategy,
    IrregularIntervalPolicy,
    MeasurementSemantics,
    MeasurementUnit,
)
from campus_forecast.services import (
    load_dataset_directory,
    run_leave_one_building_out_suite,
    run_occupancy_experiment,
    run_probabilistic_experiment,
    run_robustness_experiment,
    run_training_experiment,
)
from campus_forecast.storage import persist_result, sessions_for_artifacts, upsert_dataset
from campus_forecast.utils import json_dump, stable_hash

APPROVED_ANALYSIS_PERIOD = (
    "2017-07-25T00:00:00+05:30",
    "2017-10-22T23:50:00+05:30",
)


def occupancy_error_propagation(occupancy: pd.DataFrame, energy: pd.DataFrame) -> dict:
    keys = ["building_id", "issue_timestamp", "target_timestamp", "horizon_step"]
    paired = occupancy.merge(
        energy, on=keys, suffixes=("_occupancy", "_energy"), validate="one_to_one"
    )
    paired = paired.dropna(
        subset=["actual_occupancy", "p50_occupancy", "actual_energy", "p50_energy"]
    )
    if paired.empty:
        return {"matched_pairs": 0}
    oe = np.abs(paired.actual_occupancy - paired.p50_occupancy)
    ee = np.abs(paired.actual_energy - paired.p50_energy)
    correlation = (
        float(oe.corr(ee, method="spearman")) if oe.nunique() > 1 and ee.nunique() > 1 else None
    )
    return {
        "matched_pairs": len(paired),
        "spearman_absolute_error_association": correlation,
        "mean_absolute_occupancy_error": float(oe.mean()),
        "mean_absolute_energy_error": float(ee.mean()),
        "interpretation": "Descriptive occupancy/energy error association; not causal propagation or an independent-record significance test",
    }


def completed_task_is_intact(row: dict, experiments: Path) -> bool:
    """Trust a completed manifest entry only while its result files still exist."""
    result = row.get("result") or {}
    identities = [row["experiment_id"]] if row.get("experiment_id") else []
    identities += [fold["experiment_id"] for fold in result.get("completed_folds", [])]
    for identity in identities:
        path = experiments / f"{identity}.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        predictions = record.get("model_architecture", {}).get("predictions_path")
        if predictions and not Path(predictions).exists():
            return False
    return not result.get("path") or Path(result["path"]).exists()


def experimental_condition(record: dict) -> str:
    """A seed is the sole condition allowed to vary within an aggregate."""
    corruption = {
        k: v
        for k, v in record.get("corruption_configuration", {}).items()
        if k not in {"seed", "clean_test_rows", "corrupted_test_rows", "realized_exposure"}
    }
    return json.dumps(
        {
            "dataset": record["dataset_id"],
            "version": record["dataset_version"],
            "building": record["building_id"],
            "model": record["model_name"],
            "features": record["feature_configuration"],
            "horizon": record["forecast_horizon_steps"],
            "lookback": record["input_window_steps"],
            "target_unit": record["target_unit"],
            "corruption": corruption,
            "measurement": record.get("measurement_metadata", {}).get(
                "energy_measurement_config", {}
            ),
            "occupancy_model": record.get("measurement_metadata", {}).get("occupancy_model"),
            "train_period": record.get("train_period"),
            "test_period": record.get("test_period"),
            "hyperparameters": {
                k: v
                for k, v in record.get("hyperparameters", {}).items()
                if k not in {"seed", "random_seed", "random_state"}
            },
        },
        sort_keys=True,
    )


def summarize_pilot(artifact_root="artifacts") -> dict:
    """Report only persisted pilot experiments and exactly matched energy labels."""
    from campus_forecast.evaluation.comparison import require_compatible
    from campus_forecast.evaluation.metrics import evaluate_point

    root = Path(artifact_root)
    pilot = json.loads((root / "reports/research-pilot.json").read_text(encoding="utf-8"))
    records = [
        json.loads(
            (root / "experiments" / f"{row['experiment_id']}.json").read_text(encoding="utf-8")
        )
        for row in pilot["completed"]
    ]
    report = {
        "pilot": pilot,
        "results": [],
        "paired_point_probabilistic": [],
        "limitations": [
            "One building, seed 17, 10-minute horizon and 14-day input period",
            "Short test period provides limited independent day blocks",
            "No claim of significant improvement or full DECODE reproduction",
        ],
    }
    for record in records:
        predictions = pd.read_csv(record["model_architecture"]["predictions_path"])
        report["results"].append(
            {
                "experiment_id": record["experiment_id"],
                "model": record["model_name"],
                "features": record["feature_configuration"],
                "target_unit": record["target_unit"],
                "metrics": record["metrics"],
                "training_duration_seconds": record.get("training_duration_seconds"),
                "scored_pairs": len(predictions),
                "test_period": record["test_period"],
                "independent_target_days": int(
                    pd.to_datetime(predictions.target_timestamp, utc=True).dt.normalize().nunique()
                ),
                "day_bootstrap": forecast_confidence_intervals(predictions, seed=pilot["seed"]),
            }
        )
    quantile = next((r for r in records if r["model_name"] == "quantile_direct_conformal"), None)
    for point in records:
        if (
            quantile is None
            or point["feature_configuration"] != FeatureConfiguration.ENERGY_ONLY.value
            or point == quantile
        ):
            continue
        require_compatible([point, quantile])
        keys = ["building_id", "issue_timestamp", "target_timestamp", "horizon_step"]
        pair = pd.read_csv(point["model_architecture"]["predictions_path"]).merge(
            pd.read_csv(quantile["model_architecture"]["predictions_path"]),
            on=keys,
            suffixes=("_point", "_quantile"),
            validate="one_to_one",
        )
        if not np.allclose(pair.actual_point, pair.actual_quantile):
            raise ValueError("Point/probabilistic labels differ")
        report["paired_point_probabilistic"].append(
            {
                "point_experiment": point["experiment_id"],
                "quantile_experiment": quantile["experiment_id"],
                "matched_pairs": len(pair),
                "point": evaluate_point(pair.actual_point, pair.p50_point),
                "quantile_p50": evaluate_point(pair.actual_point, pair.p50_quantile),
            }
        )
    ablations = [
        r
        for r in records
        if r["model_name"] == "random_forest"
        and r["feature_configuration"]
        in {
            FeatureConfiguration.ENERGY_ONLY.value,
            FeatureConfiguration.PREDICTED_OCCUPANCY.value,
            FeatureConfiguration.ORACLE_OCCUPANCY.value,
        }
    ]
    if len(ablations) == 3:
        frames = {
            r["experiment_id"]: pd.read_csv(r["model_architecture"]["predictions_path"])
            for r in ablations
        }
        keys = ["building_id", "issue_timestamp", "target_timestamp", "horizon_step"]
        common = None
        for frame in frames.values():
            index = pd.MultiIndex.from_frame(frame[keys])
            common = index if common is None else common.intersection(index)
        report["occupancy_ablation_common_cohort"] = []
        for r in ablations:
            frame = frames[r["experiment_id"]].set_index(keys).loc[common].reset_index()
            path = root / "predictions" / f"{r['experiment_id']}-common-occupancy-cohort.csv"
            frame.to_csv(path, index=False)
            report["occupancy_ablation_common_cohort"].append(
                {
                    "experiment_id": r["experiment_id"],
                    "features": r["feature_configuration"],
                    "matched_pairs": len(frame),
                    "predictions_path": str(path),
                    "metrics": evaluate_point(frame.actual, frame.p50),
                }
            )
    json_dump(report, root / "reports/research-pilot-results.json")
    return report


def select_shared_period(
    sources: dict, config: EnergyMeasurementConfig, *, days=90
) -> tuple[str, str]:
    """Choose a common fixed-duration cohort solely from modality availability."""
    aligned = merge_modalities(
        sources["energy"],
        sources["occupancy"],
        sources["weather"],
        sources["calendar"],
        energy_config=config,
    )
    counts = {}
    for building, frame in aligned.groupby("building_id", sort=True):
        frame = frame.sort_values("timestamp").reset_index(drop=True)
        observed_occupancy = frame.occupancy.notna()
        frame["occupancy"] = frame.occupancy.ffill(limit=6)
        for column in ("temperature_c", "humidity_pct"):
            frame[column] = frame[column].ffill(limit=3)
        present = (
            frame[
                [
                    "energy_wh",
                    "occupancy",
                    "temperature_c",
                    "humidity_pct",
                    "working_day",
                    "high_activity",
                ]
            ]
            .notna()
            .all(axis=1)
        )
        history = present.rolling(144, min_periods=144).sum().eq(144)
        targets = (
            (frame.energy_wh.notna() & observed_occupancy)
            .rolling(144, min_periods=144)
            .sum()
            .eq(144)
            .shift(-144, fill_value=False)
        )
        available = pd.Series(
            (history & targets).to_numpy(),
            index=pd.DatetimeIndex(frame.timestamp).tz_convert("Asia/Kolkata"),
        )
        counts[building] = available.resample("1D").sum()
    daily = pd.DataFrame(counts).fillna(0)
    windows = daily.rolling(days, min_periods=days).sum()
    scores = windows.min(axis=1).dropna()
    if scores.empty or scores.max() <= 0:
        raise DataUnavailableError("No shared period supports every building's required modalities")
    end_day = scores.idxmax()
    start = end_day - pd.Timedelta(days=days - 1)
    end = end_day + pd.Timedelta(days=1) - pd.Timedelta(minutes=10)
    return start.isoformat(), end.isoformat()


def run_research_suite(
    *,
    root="data/raw/i_blend",
    artifact_root="artifacts",
    seeds=(17, 42, 73),
    horizons=("10m", "1h", "6h", "24h"),
    lookback_hours=24,
    analysis_days=90,
    plan_only=False,
    stages=(
        "baseline",
        "occupancy",
        "transfer",
        "probabilistic",
        "robustness",
        "explainability",
        "sensitivity",
        "statistics",
    ),
) -> dict:
    artifact_root = Path(artifact_root)
    reports = artifact_root / "reports"
    pilot_path = reports / "research-pilot.json"
    if (
        not pilot_path.exists()
        or json.loads(pilot_path.read_text(encoding="utf-8")).get("status") != "completed"
    ):
        json_dump(
            {
                "status": "blocked_pilot",
                "pilot_path": str(pilot_path),
                "seeds": list(seeds),
                "horizons": list(horizons),
                "completed": [],
                "reason": "Complete the required pilot before the full matrix",
            },
            reports / "research-suite.json",
        )
        raise DataUnavailableError(
            "Run the real-data pilot successfully before launching the full matrix"
        )
    experiments = artifact_root / "experiments"
    config = EnergyMeasurementConfig(
        source_unit=MeasurementUnit.W,
        semantics=MeasurementSemantics.INSTANTANEOUS_POWER,
        source_column="power",
        expected_interval_minutes=1,
        irregular_interval_policy=IrregularIntervalPolicy.USE_ACTUAL_INTERVAL,
        minimum_coverage=1,
    )
    audit = audit_directory(root, energy_config=config)
    json_dump(audit, reports / "i-blend-audit.json")
    provenance = source_provenance(root, discover_files(root))
    if (
        json.loads(pilot_path.read_text(encoding="utf-8")).get("dataset_version")
        != provenance["fingerprint"]
    ):
        raise DataUnavailableError("The successful pilot belongs to different source files")
    destination = reports / "research-suite.json"
    manifest = {
        "data_provenance": provenance,
        "seeds": list(seeds),
        "horizons": list(horizons),
        "lookback_hours": lookback_hours,
        "measurement": config.to_dict(),
        "stages": list(stages),
        "completed": [],
        "failed": [],
        "skipped": [],
        "assumptions": [
            "70/15/15 chronological split with purged cross-boundary targets",
            "historical observed weather only",
            "zero-shot permits historical target inference context",
            "tree occupancy refits on expanding daily blocks; early warmup uses causal seasonal naive",
            "few-shot uses pooled refitting rather than neural fine-tuning",
        ],
    }
    if (
        not audit["research_ready"]
        or not provenance["verified_official_i_blend"]
        or audit["observed_energy_building_count"] != 7
    ):
        manifest.update(
            status="blocked_data",
            reason="Seven audited buildings and verified official source files are required; no synthetic replacements or research metrics generated",
            official_download="https://doi.org/10.6084/m9.figshare.c.3893581",
        )
        json_dump(manifest, destination)
        raise DataUnavailableError(
            f"Research evaluation blocked by source-data availability/provenance; see {destination}"
        )
    def execute(key, action):
        if key in completed_keys:
            return
        manifest["status"] = "running"
        json_dump(manifest, destination)
        try:
            result = action()
            if result.get("status") in {"failed", "partial_failure"}:
                raise DataUnavailableError(
                    "Workflow has incomplete tasks; inspect its persisted manifest"
                )
            manifest["completed"].append(
                {
                    "task": key,
                    "experiment_id": result.get("experiment_id"),
                    "result": result if "experiment_id" not in result else None,
                }
            )
        except Exception as exc:
            manifest["failed"].append({"task": key, "error": f"{type(exc).__name__}: {exc}"})
        json_dump(manifest, destination)

    buildings = sorted(audit["coverage_by_kind"]["energy"]["buildings"])
    coverage_groups = {}
    for r in audit["reports"]:
        kind = r["source_kind"]
        if kind not in {"energy", "occupancy", "weather", "calendar"}:
            continue
        key = (kind, tuple(r["buildings"]) if kind in {"energy", "occupancy"} else "campus")
        start, end = pd.Timestamp(r["timestamp_start"]), pd.Timestamp(r["timestamp_end"])
        previous = coverage_groups.get(key, (start, end))
        coverage_groups[key] = (min(start, previous[0]), max(end, previous[1]))
    common_start = max(value[0] for value in coverage_groups.values())
    common_end = min(value[1] for value in coverage_groups.values())
    if common_start >= common_end:
        manifest.update(
            status="blocked_modalities",
            reason="No common energy, occupancy, weather and calendar period",
        )
        json_dump(manifest, destination)
        raise DataUnavailableError(manifest["reason"])
    if analysis_days == 90:
        analysis_period = APPROVED_ANALYSIS_PERIOD
        start, end = map(pd.Timestamp, analysis_period)
        if not common_start <= start <= end <= common_end:
            raise DataUnavailableError("Source coverage does not span the approved study interval")
        manifest["selection"] = "Fixed approved 90-day study interval"
    else:
        sources = load_dataset_directory(root, energy_config=config)
        analysis_period = select_shared_period(sources, config, days=analysis_days)
        manifest["selection"] = "Exploratory availability-ranked shared period"
    manifest["analysis_period"] = analysis_period
    manifest["analysis_days"] = analysis_days
    run_id = stable_hash(
        {
            "fingerprint": provenance["fingerprint"],
            "seeds": seeds,
            "horizons": horizons,
            "lookback": lookback_hours,
            "stages": stages,
            "measurement": config.to_dict(),
            "analysis_period": analysis_period,
        }
    )
    manifest["suite_id"] = run_id
    if plan_only:
        manifest.update(
            status="prepared_for_larger_computer",
            completed=[],
            model_policy="Existing unrestricted models retained at user request",
            pilot_manifest=str(pilot_path),
            full_matrix_executed=False,
            planned_protocol={
                "baseline_models": [
                    "persistence",
                    "seasonal_naive",
                    "linear_regression",
                    "decision_tree",
                    "random_forest",
                    "decode_lstm",
                ],
                "feature_configurations": [
                    configuration.value for configuration in FeatureConfiguration
                ],
                "primary_decode_features": FeatureConfiguration.HISTORICAL_OCCUPANCY.value,
                "transfer_features": FeatureConfiguration.ENERGY_ONLY.value,
                "optional_predicted_occupancy_transfer": {
                    "stage": "transfer-occupancy",
                    "features": FeatureConfiguration.PREDICTED_OCCUPANCY.value,
                    "occupancy_model": "seasonal_naive",
                    "adaptation": "pooled source-plus-target refit",
                },
                "planned_target_folds": buildings,
                "adaptation_label_days": [1, 3, 7, 14, 30],
                "missing_percentages": [5, 10, 20, 30],
                "outage_hours": [6, 24],
                "occupancy_noise_standard_deviation": 5,
                "imputation": "causal",
                "coverage_thresholds": [0.8, 0.9, 0.95, 1.0],
                "normalization": "training-only Min-Max, inverse energy predictions before metrics",
                "lstm": {
                    "layers": 1,
                    "hidden_units": 32,
                    "dense_units": [5, 5],
                    "optimizer": "RMSProp",
                    "batch_size": 64,
                    "default_epochs": 20,
                    "early_stopping": "validation loss, patience 5",
                },
                "forest_depth_cap": None,
                "uncertainty": "paired day and seven-day block bootstrap, with seeds held as separate runs",
            },
        )
        json_dump(manifest, reports / "research-execution-plan.json")
        return manifest

    # Resume only the same protocol, exact interval and source fingerprint.
    if destination.exists():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        if previous.get("suite_id") == run_id:
            for row in previous.get("completed", []):
                if completed_task_is_intact(row, experiments):
                    manifest["completed"].append(row)
                else:
                    manifest["skipped"].append(
                        {"task": row["task"], "reason": "saved result files missing; rerunning"}
                    )
    completed_keys = {row["task"] for row in manifest["completed"]}

    sessions = sessions_for_artifacts(artifact_root)

    def save(result):
        persist_result(result, sessions)

    base = {
        "root": root,
        "dataset_id": "i_blend",
        "dataset_version": provenance["fingerprint"],
        "lookback_hours": lookback_hours,
        "energy_config": config,
        "experiment_root": experiments,
        "analysis_period": analysis_period,
    }

    def persisted(action, **kwargs):
        result = action(**kwargs)
        save(result)
        return result

    for building in buildings:
        for horizon in horizons:
            for seed in seeds:
                context = {
                    **base,
                    "building_id": building,
                    "horizon_name": horizon,
                    "random_seed": seed,
                }
                if "baseline" in stages:
                    for features in FeatureConfiguration:
                        for model in (
                            "persistence",
                            "seasonal_naive",
                            "linear_regression",
                            "decision_tree",
                            "random_forest",
                            "decode_lstm",
                        ):
                            execute(
                                f"baseline/{building}/{horizon}/{seed}/{features.value}/{model}",
                                lambda c=context, m=model, f=features: persisted(
                                    run_training_experiment,
                                    **c,
                                    model_name=m,
                                    feature_configuration=f,
                                ),
                            )
                if "occupancy" in stages:
                    for occupancy_model in ("seasonal_naive", "tree"):
                        execute(
                            f"occupancy/{building}/{horizon}/{seed}/{occupancy_model}",
                            lambda c=context, m=occupancy_model: persisted(
                                run_occupancy_experiment,
                                **{k: v for k, v in c.items() if k != "energy_config"},
                                model_name=m,
                            ),
                        )
                    for features in (
                        FeatureConfiguration.ENERGY_ONLY,
                        FeatureConfiguration.HISTORICAL_OCCUPANCY,
                        FeatureConfiguration.ENERGY_WEATHER_CALENDAR,
                        FeatureConfiguration.PREDICTED_OCCUPANCY,
                        FeatureConfiguration.ORACLE_OCCUPANCY,
                    ):
                        execute(
                            f"occupancy-energy/{building}/{horizon}/{seed}/{features.value}",
                            lambda c=context, f=features: persisted(
                                run_training_experiment,
                                **c,
                                model_name="random_forest",
                                feature_configuration=f,
                                occupancy_model_name="tree",
                            ),
                        )
                if "probabilistic" in stages:
                    execute(
                        f"probabilistic/{building}/{horizon}/{seed}",
                        lambda c=context: persisted(
                            run_probabilistic_experiment,
                            **c,
                            feature_configuration=FeatureConfiguration.ENERGY_CALENDAR,
                        ),
                    )
                if "robustness" in stages:
                    for mode in ("weather", "occupancy", "combined"):
                        features = (
                            FeatureConfiguration.ENERGY_WEATHER_CALENDAR
                            if mode == "weather"
                            else FeatureConfiguration.PREDICTED_OCCUPANCY
                        )
                        columns = (
                            ("temperature_c", "humidity_pct")
                            if mode == "weather"
                            else (
                                ("occupancy",)
                                if mode == "occupancy"
                                else ("occupancy", "temperature_c", "humidity_pct")
                            )
                        )
                        cases = [
                            (
                                f"missing-{percent}",
                                CorruptionConfig(
                                    seed=seed,
                                    occupancy_missing_percent=percent if mode != "weather" else 0,
                                    weather_missing_percent=percent if mode != "occupancy" else 0,
                                ),
                            )
                            for percent in (5, 10, 20, 30)
                        ]
                        cases.extend(
                            (
                                f"outage-{hours}",
                                CorruptionConfig(
                                    seed=seed, outage_hours=hours, outage_column_groups=columns
                                ),
                            )
                            for hours in (6, 24)
                        )
                        # Noise is an occupancy-only corruption; repeating it as a
                        # "combined" case would only duplicate the same experiment.
                        if mode == "occupancy":
                            cases.append(
                                ("noise-5", CorruptionConfig(seed=seed, occupancy_noise_std=5))
                            )
                        for label, corruption in cases:
                            execute(
                                f"robustness/{building}/{horizon}/{seed}/{mode}/{label}",
                                lambda c=context, f=features, k=corruption: persisted(
                                    run_robustness_experiment,
                                    **c,
                                    model_name="random_forest",
                                    feature_configuration=f,
                                    corruption=k,
                                    imputation_strategy=ImputationStrategy.CAUSAL,
                                ),
                            )
        if "sensitivity" in stages:
            for threshold in (0.8, 0.9, 0.95, 1.0):
                execute(
                    f"coverage-sensitivity/{building}/{threshold}",
                    lambda b=building, t=threshold: persisted(
                        run_training_experiment,
                        **{**base, "energy_config": replace(config, minimum_coverage=t)},
                        building_id=b,
                        model_name="linear_regression",
                        horizon_name="10m",
                        random_seed=seeds[0],
                        feature_configuration=FeatureConfiguration.ENERGY_CALENDAR,
                    ),
                )
    transfer_stages = (
        ("transfer", FeatureConfiguration.ENERGY_ONLY),
        ("transfer-occupancy", FeatureConfiguration.PREDICTED_OCCUPANCY),
    )
    for stage, features in transfer_stages:
        if stage not in stages:
            continue
        for horizon in horizons:
            for seed in seeds:
                execute(
                    f"{stage}/{horizon}/{seed}",
                    lambda h=horizon, s=seed, f=features: run_leave_one_building_out_suite(
                        **base,
                        model_name="random_forest",
                        horizon_name=h,
                        random_seed=s,
                        feature_configuration=f,
                        occupancy_model_name="seasonal_naive",
                        adaptation_days=(1, 3, 7, 14, 30),
                        on_completed=save,
                    ),
                )
    # A shared artifact directory can contain pilot, interactive and other-suite records.
    record_ids = {
        row["experiment_id"] for row in manifest["completed"] if row.get("experiment_id")
    }
    for row in manifest["completed"]:
        for fold in (row.get("result") or {}).get("completed_folds", []):
            record_ids.add(fold["experiment_id"])
    records = []
    for path in sorted(experiments.glob("*.json")):
        if path.stem in record_ids:
            record = json.loads(path.read_text(encoding="utf-8"))
            if (
                record.get("dataset_version") == provenance["fingerprint"]
                and record.get("status") == "completed"
            ):
                records.append(record)
    statistics = {
        "seed_summaries": {},
        "confidence_intervals": {},
        "paired_occupancy_comparisons": [],
        "occupancy_error_propagation": [],
    }
    for record in records:
        execute(
            f"report/{record['experiment_id']}",
            lambda r=record: {
                "path": str(generate_html_report(r, reports / f"{r['experiment_id']}.html"))
            },
        )
        checkpoint = record.get("checkpoint_path")
        if (
            "explainability" in stages
            and checkpoint
            and record["model_name"] in {"decision_tree", "random_forest"}
        ):
            for h in range(1, record["forecast_horizon_steps"] + 1):

                def explain(r=record, step=h):
                    import joblib

                    result = explain_checkpoint(
                        joblib.load(r["checkpoint_path"]), horizon_step=step
                    )
                    json_dump(result, reports / f"{r['experiment_id']}-explanation-h{step}.json")
                    return {"horizon": step}

                execute(f"explanation/{record['experiment_id']}/{h}", explain)
        path = record.get("model_architecture", {}).get("predictions_path")
        if "statistics" in stages and path:
            statistics["confidence_intervals"][record["experiment_id"]] = (
                forecast_confidence_intervals(pd.read_csv(path), seed=seeds[0])
            )
    if "statistics" in stages:
        groups = {}
        for r in records:
            key = experimental_condition(r)
            groups.setdefault(key, []).append(r)
        for key, group in groups.items():
            statistics["seed_summaries"][key] = {
                metric: seed_summary(
                    [r["metrics"][metric] for r in group if r["metrics"].get(metric) is not None]
                )
                for metric in set().union(*(r["metrics"] for r in group))
            }
        keys = ["building_id", "issue_timestamp", "target_timestamp", "horizon_step"]
        for r in records:
            feature_path = r.get("model_architecture", {}).get("occupancy_features_path")
            if (
                feature_path
                and r["feature_configuration"] == FeatureConfiguration.PREDICTED_OCCUPANCY.value
            ):
                occupancy = pd.read_csv(feature_path).rename(
                    columns={"timestamp": "target_timestamp", "occupancy_pred": "p50"}
                )
                energy = pd.read_csv(r["model_architecture"]["predictions_path"])
                if "actual" in occupancy:
                    error_pairs = occupancy.merge(
                        energy, on=keys, suffixes=("_occupancy", "_energy"), validate="one_to_one"
                    )
                    error_pairs = error_pairs.dropna(
                        subset=["actual_occupancy", "p50_occupancy", "actual_energy", "p50_energy"]
                    )
                    error_pairs["absolute_occupancy_error"] = (
                        error_pairs.actual_occupancy - error_pairs.p50_occupancy
                    ).abs()
                    error_pairs["absolute_energy_error"] = (
                        error_pairs.actual_energy - error_pairs.p50_energy
                    ).abs()
                    error_path = reports / f"{r['experiment_id']}-occupancy-energy-errors.csv"
                    error_pairs.to_csv(error_path, index=False)
                    for (building, horizon), part in occupancy.groupby(
                        ["building_id", "horizon_step"]
                    ):
                        statistics["occupancy_error_propagation"].append(
                            {
                                "experiment_id": r["experiment_id"],
                                "building_id": building,
                                "horizon_step": int(horizon),
                                "error_pairs_path": str(error_path),
                                **occupancy_error_propagation(part, energy),
                            }
                        )
            if (
                r["feature_configuration"]
                not in {
                    FeatureConfiguration.PREDICTED_OCCUPANCY.value,
                    FeatureConfiguration.ORACLE_OCCUPANCY.value,
                }
                or r["model_name"] != "random_forest"
            ):
                continue
            baselines = [
                b
                for b in records
                if b["model_name"] == r["model_name"]
                and b["building_id"] == r["building_id"]
                and b["random_seed"] == r["random_seed"]
                and b["forecast_horizon_steps"] == r["forecast_horizon_steps"]
                and b["feature_configuration"]
                in {
                    FeatureConfiguration.ENERGY_ONLY.value,
                    FeatureConfiguration.ENERGY_WEATHER_CALENDAR.value,
                }
                and b["dataset_id"] == r["dataset_id"]
                and b["dataset_version"] == r["dataset_version"]
                and b["target_unit"] == r["target_unit"]
                and b["test_period"] == r["test_period"]
                and b["input_window_steps"] == r["input_window_steps"]
                and b.get("corruption_configuration", {}) == r.get("corruption_configuration", {})
                and b.get("measurement_metadata", {}).get("energy_measurement_config")
                == r.get("measurement_metadata", {}).get("energy_measurement_config")
            ]
            if not baselines:
                continue
            for b in baselines:
                pair = pd.read_csv(b["model_architecture"]["predictions_path"]).merge(
                    pd.read_csv(r["model_architecture"]["predictions_path"]),
                    on=keys,
                    suffixes=("_baseline", "_candidate"),
                    validate="one_to_one",
                )
                for h, part in pair.groupby("horizon_step"):
                    if not np.allclose(part.actual_baseline, part.actual_candidate):
                        raise ValueError("Paired energy labels differ on matched forecast keys")
                    for days in (1, 7):
                        statistics["paired_occupancy_comparisons"].append(
                            {
                                "baseline": b["experiment_id"],
                                "candidate": r["experiment_id"],
                                "horizon_step": int(h),
                                "matched_pairs": len(part),
                                "feature_ablation": True,
                                **paired_block_comparison(
                                    part.actual_baseline,
                                    part.p50_baseline,
                                    part.p50_candidate,
                                    part.target_timestamp,
                                    block_days=days,
                                    seed=seeds[0],
                                ),
                            }
                        )
        json_dump(statistics, reports / "research-statistics.json")
    manifest["status"] = "completed" if not manifest["failed"] else "partial_failure"
    json_dump(manifest, destination)
    return manifest


def run_real_data_pilot(*, root="data/raw/i_blend", artifact_root="artifacts", seed=17) -> dict:
    """Exercise one audited building, retaining explicit modality blockers."""
    from campus_forecast.data.coverage import coverage_sensitivity
    from campus_forecast.evaluation.explainability import ScenarioRequest, scenario_prediction

    artifact_root = Path(artifact_root)
    reports = artifact_root / "reports"
    config = EnergyMeasurementConfig(
        source_unit=MeasurementUnit.W,
        semantics=MeasurementSemantics.INSTANTANEOUS_POWER,
        source_column="power",
        expected_interval_minutes=1,
        minimum_coverage=1,
    )
    audit = audit_directory(root, energy_config=config)
    json_dump(audit, reports / "i-blend-audit.json")
    provenance = source_provenance(root, discover_files(root))
    if not audit["research_ready"] or not provenance["verified_official_i_blend"]:
        raise DataUnavailableError("Pilot requires audited official sources")
    building = sorted(audit["coverage_by_kind"]["energy"]["buildings"])[0]
    sources = load_dataset_directory(root, energy_config=config, building_id=building)
    grid = sources["energy"]
    grid.to_csv(artifact_root / "reports" / f"{building}-energy-coverage.csv", index=False)
    json_dump(coverage_sensitivity(grid), reports / f"{building}-coverage-sensitivity.json")
    # Select by all-modality window availability, before fitting any model.
    aligned = merge_modalities(
        grid, sources["occupancy"], sources["weather"], sources["calendar"], energy_config=config
    )
    original_occupancy = aligned.occupancy.notna()
    aligned["occupancy"] = aligned.occupancy.ffill(limit=6)
    for column in ("temperature_c", "humidity_pct"):
        aligned[column] = aligned[column].ffill(limit=3)
    required = [
        "energy_wh",
        "occupancy",
        "temperature_c",
        "humidity_pct",
        "working_day",
        "high_activity",
    ]
    observed = aligned[required].notna().all(axis=1)
    valid = observed.rolling(144, min_periods=144).sum().eq(144)
    valid &= aligned.energy_wh.shift(-1).notna() & original_occupancy.shift(-1, fill_value=False)
    months = sorted(aligned.timestamp.dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m").unique())
    candidates = []
    for month in months:
        candidate_start = pd.Timestamp(month + "-01", tz="Asia/Kolkata")
        candidate_end = candidate_start + pd.Timedelta(days=14) - pd.Timedelta(minutes=10)
        mask = aligned.timestamp.between(candidate_start, candidate_end)
        positions = np.flatnonzero(mask)
        if len(positions) != 14 * 144:
            continue
        n = len(positions)
        flags = valid.iloc[positions].to_numpy().copy()
        flags[:144] = False
        # Purge the boundary issue whose next target belongs to the next split.
        counts = [
            int(flags[: int(n * 0.7) - 1].sum()),
            int(flags[int(n * 0.7) : int(n * 0.85) - 1].sum()),
            int(flags[int(n * 0.85) : n - 1].sum()),
        ]
        if min(counts) > 0:
            candidates.append((min(counts), sum(counts), candidate_start, candidate_end, counts))
    if not candidates:
        raise DataUnavailableError(
            "No fourteen-day pilot period supports all required modalities and splits"
        )
    _, _, start, end, eligible_counts = max(candidates, key=lambda row: (row[0], row[1]))
    period = (start.isoformat(), end.isoformat())
    manifest = {
        "status": "running",
        "dataset_version": provenance["fingerprint"],
        "building": building,
        "analysis_period": period,
        "seed": seed,
        "horizon": "10m",
        "lookback_hours": 24,
        "selection": "First building; first 14 days of each month considered; maximize the smallest all-modality eligible split count, then total count, before fitting",
        "eligible_common_split_counts": eligible_counts,
        "completed": [],
        "blocked": [],
        "failed": [],
    }
    destination = reports / "research-pilot.json"
    previous_records = {}
    if destination.exists():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        if previous.get("dataset_version") == provenance["fingerprint"] and previous.get(
            "analysis_period"
        ) == list(period):
            for row in previous.get("completed", []):
                path = artifact_root / "experiments" / f"{row['experiment_id']}.json"
                if path.exists():
                    previous_records[row["task"]] = json.loads(path.read_text(encoding="utf-8"))
    reference = previous_records.get("A_energy_only/random_forest")
    sessions = sessions_for_artifacts(artifact_root)
    session = sessions()
    try:
        upsert_dataset(
            session,
            dataset_id="i_blend",
            identifier="I-BLEND",
            version=provenance["fingerprint"],
            root_path=str(Path(root).resolve()),
            audit=audit,
        )
    finally:
        session.close()
    context = dict(
        root=root,
        dataset_id="i_blend",
        dataset_version=provenance["fingerprint"],
        building_id=building,
        horizon_name="10m",
        lookback_hours=24,
        random_seed=seed,
        energy_config=config,
        experiment_root=artifact_root / "experiments",
        analysis_period=period,
    )

    def execute(label, action):
        json_dump(manifest, destination)
        try:
            candidate = previous_records.get(label)
            periods_match = (
                reference
                and candidate
                and all(
                    candidate.get(key) == reference.get(key)
                    for key in ("train_period", "validation_period", "test_period")
                )
            )
            reusable = candidate and (label.startswith("occupancy/") or periods_match)
            if reusable:
                prediction_path = candidate.get("model_architecture", {}).get("predictions_path")
                reusable = prediction_path and Path(prediction_path).exists()
            result = candidate if reusable else action()
            persist_result(result, sessions)
            generate_html_report(result, reports / f"{result['experiment_id']}.html")
            manifest["completed"].append({"task": label, "experiment_id": result["experiment_id"]})
            print(f"Completed {label}: {result['experiment_id']}", flush=True)
            return result
        except DataUnavailableError as exc:
            manifest["blocked"].append({"task": label, "reason": str(exc)})
        except Exception as exc:
            manifest["failed"].append({"task": label, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            json_dump(manifest, destination)

    for features, model in (
        (FeatureConfiguration.ENERGY_ONLY, "random_forest"),
        (FeatureConfiguration.ENERGY_ONLY, "decode_lstm"),
        (FeatureConfiguration.ENERGY_CALENDAR, "random_forest"),
        (FeatureConfiguration.HISTORICAL_OCCUPANCY, "decode_lstm"),
        (FeatureConfiguration.PREDICTED_OCCUPANCY, "random_forest"),
        (FeatureConfiguration.ORACLE_OCCUPANCY, "random_forest"),
    ):
        result = execute(
            f"{features.value}/{model}",
            lambda f=features, m=model: run_training_experiment(
                **context, model_name=m, feature_configuration=f, occupancy_model_name="tree"
            ),
        )
        if result and model == "random_forest":
            import joblib

            payload = joblib.load(result["checkpoint_path"])
            json_dump(
                explain_checkpoint(payload, horizon_step=1),
                reports / f"{result['experiment_id']}-explanation-h1.json",
            )
            if features == FeatureConfiguration.ENERGY_CALENDAR:
                json_dump(
                    scenario_prediction(
                        payload["model"],
                        payload["reference_features"],
                        ScenarioRequest(working_day_override=0),
                    ),
                    reports / f"{result['experiment_id']}-scenario.json",
                )
    execute(
        "occupancy/seasonal_naive",
        lambda: run_occupancy_experiment(
            **{k: v for k, v in context.items() if k != "energy_config"},
            model_name="seasonal_naive",
        ),
    )
    execute(
        "probabilistic/energy_only",
        lambda: run_probabilistic_experiment(
            **context, feature_configuration=FeatureConfiguration.ENERGY_ONLY
        ),
    )
    execute(
        "robustness/weather",
        lambda: run_robustness_experiment(
            **context,
            model_name="random_forest",
            feature_configuration=FeatureConfiguration.ENERGY_WEATHER_CALENDAR,
            corruption=CorruptionConfig(seed=seed, weather_missing_percent=5),
            imputation_strategy=ImputationStrategy.CAUSAL,
        ),
    )
    manifest["status"] = (
        "failed"
        if manifest["failed"]
        else ("blocked_modalities" if manifest["blocked"] else "completed")
    )
    manifest["full_matrix_permitted"] = manifest["status"] == "completed"
    json_dump(manifest, destination)
    summarize_pilot(artifact_root)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Execute provenance-gated real I-BLEND research workflows"
    )
    parser.add_argument("--root", default="data/raw/i_blend")
    parser.add_argument("--artifact-root", default="artifacts")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 73])
    parser.add_argument(
        "--horizons",
        nargs="+",
        choices=["10m", "1h", "6h", "24h"],
        default=["10m", "1h", "6h", "24h"],
    )
    parser.add_argument("--lookback-hours", type=int, default=24)
    parser.add_argument("--analysis-days", type=int, default=90)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="Run one small real-data pilot")
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=[
            "baseline",
            "occupancy",
            "transfer",
            "transfer-occupancy",
            "probabilistic",
            "robustness",
            "explainability",
            "sensitivity",
            "statistics",
        ],
    )
    options = vars(parser.parse_args(argv))
    if options.pop("pilot"):
        result = run_real_data_pilot(
            root=options["root"], artifact_root=options["artifact_root"], seed=options["seeds"][0]
        )
        if result["status"] != "completed":
            raise SystemExit(
                "Pilot has blocked or failed tasks; see artifacts/reports/research-pilot.json"
            )
        return
    if options["stages"] is None:
        options.pop("stages")
    result = run_research_suite(**options)
    if result["status"] not in {"completed", "prepared_for_larger_computer"}:
        raise SystemExit(
            "Research suite has failed tasks; see artifacts/reports/research-suite.json"
        )


if __name__ == "__main__":
    main()
