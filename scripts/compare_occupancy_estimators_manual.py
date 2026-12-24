"""Compare two causal occupancy inputs on a shared Academic Building energy cohort."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from campus_forecast.data.loader import discover_files, normalize_source
from campus_forecast.data.provenance import source_provenance
from campus_forecast.evaluation.metrics import evaluate_point
from campus_forecast.models.baselines import NormalizedForecaster, RandomForestForecaster
from campus_forecast.schema import (
    EnergyMeasurementConfig,
    FeatureConfiguration,
    MeasurementSemantics,
    MeasurementUnit,
)
from campus_forecast.services import _partition_masks, _prepare_issue_table
from campus_forecast.utils import json_dump, stable_hash
from scripts.bounded_research_preflight import peak_working_set

PERIOD = ("2017-07-25T00:00:00+05:30", "2017-08-07T23:50:00+05:30")
ESTIMATORS = ("E1", "E2")
STEP = pd.Timedelta(minutes=10)


def occupancy_features(history: pd.Series, issues: pd.DatetimeIndex) -> pd.DataFrame:
    """Use timestamped observed values, with no forecast-time interpolation."""
    history = history.copy()
    history.index = pd.to_datetime(history.index, utc=True)
    if history.index.hasnans or history.index.has_duplicates:
        raise ValueError("Occupancy observations require unique, valid timestamps")
    history = history.loc[np.isfinite(history) & (history >= 0)].sort_index()
    issues = pd.to_datetime(issues, utc=True)
    targets = issues + STEP
    previous_day = targets - pd.Timedelta(days=1)
    exact = history.reindex(previous_day).notna() & (previous_day <= issues)
    exact = exact.to_numpy()
    last_indices = history.index.get_indexer(issues, method="pad")
    last_times = pd.Series(history.index.take(last_indices, allow_fill=True, fill_value=pd.NaT))
    recent = history.reindex(pd.DatetimeIndex(last_times)).to_numpy()
    seasonal = history.reindex(previous_day).to_numpy()
    return pd.DataFrame(
        {
            "E1_occupancy_prediction": np.where(exact, seasonal, recent),
            "E2_occupancy_prediction": recent,
            "E1_source_timestamp": pd.DatetimeIndex(pd.Series(previous_day).where(exact, last_times)),
            "E2_source_timestamp": pd.DatetimeIndex(last_times),
            "E1_used_causal_fallback": ~exact & last_times.notna().to_numpy(),
        },
        index=issues,
    )


def evaluate(rows: pd.DataFrame) -> dict:
    energy = {key: evaluate_point(rows.actual_energy_wh, rows[f"{key}_energy_wh"]) for key in ("A", *ESTIMATORS)}
    occupancy_rows = rows.dropna(subset=["actual_occupancy"])
    occupancy = {
        key: evaluate_point(occupancy_rows.actual_occupancy, occupancy_rows[f"{key}_occupancy_prediction"])
        for key in ESTIMATORS
    }
    change = {}
    for key in ESTIMATORS:
        change[key] = {
            name: 100 * (energy[key][name] / energy["A"][name] - 1) if energy["A"][name] else None
            for name in ("mae", "rmse")
        }
    return {
        "energy_count": len(rows),
        "occupancy_count": len(occupancy_rows),
        "energy_wh": energy,
        "occupancy_counts": occupancy,
        "energy_change_vs_A_percent": change,
    }


def render(result: dict) -> str:
    lines = [
        "# Occupancy estimator comparison",
        "",
        f"**Validation recommendation: {result['selection']['recommended']}.** Selection used minimum "
        "validation energy MAE among E1 and E2, with RMSE then estimator ID as tie-breakers. "
        "All forests were fitted on the identical training cohort, and the test predictions were generated after selection.",
        "",
        "Academic Building, 25 July–7 August 2017 IST, 10-minute direct forecast, 24-hour lookback, seed 17. "
        "A uses 144 energy lags. E1 and E2 each add one predicted occupancy input. Weather and calendar were excluded "
        "from all arms. Historical energy targets use 100% valid-duration bins from the verified I-BLEND power release.",
        "",
        "| Partition | Model | Energy n | Energy MAE Wh | Energy RMSE Wh | WAPE % | R² | CV(RMSE) % | Occupancy n | Occupancy MAE | Occupancy RMSE | Energy MAE change vs A | Energy RMSE change vs A |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(value):
        return "—" if value is None else f"{value:.3f}"

    def append_metrics(label, record):
        for key, metric in record["energy_wh"].items():
            occ = record["occupancy_counts"].get(key, {})
            change = record["energy_change_vs_A_percent"].get(key, {})
            fields = [label, key, str(record["energy_count"])]
            fields.extend(fmt(metric[k]) for k in ("mae", "rmse", "wape_percent", "r2", "cv_rmse_percent"))
            fields.extend([str(record["occupancy_count"]) if occ else "—", fmt(occ.get("mae")), fmt(occ.get("rmse"))])
            fields.extend(fmt(change.get(k)) for k in ("mae", "rmse"))
            lines.append("| " + " | ".join(fields) + " |")

    for split in ("validation", "test"):
        append_metrics(split, result["partitions"][split]["metrics"])
    lines += ["", "Negative percent changes represent lower errors. Occupancy errors are in recorded count units.", "", "## Per-day evaluation", "", lines[6], lines[7]]
    for split in ("validation", "test"):
        for day, metrics in result["partitions"][split]["per_day"].items():
            append_metrics(f"{split} {day}", metrics)
    lines += [
        "", "## Availability and reproducibility", "",
        "E1 uses the observed occupancy at the previous day's target clock time, falling back to the latest observation at or before issue time. "
        "E2 always uses the latest observation at or before issue time. Missing and invalid observations are skipped. "
        "Actual occupancy at the target is used only to score occupancy forecasts. Availability is measured by observation timestamp; logged sensor delivery latency is unavailable.",
        "",
        f"The common training cohort contained {result['partitions']['train']['common_rows']} rows. "
        f"Full runner time was {result['resources']['wall_seconds']:.2f} s. Peak process working set was "
        f"{result['resources']['peak_working_set_bytes'] / 2**20:.2f} MiB on Windows. "
        "The JSON records split boundaries, forest parameters, scaler state, provenance, coverage, fallback counts and per-case timings. "
        "The CSV contains exact common keys, observations, predictions and occupancy source timestamps for validation and test.",
        "",
        "This bounded comparison uses one building, period and seed. The two test splits previously published for other experiments are outside this evaluation window.",
    ]
    return "\n".join(lines) + "\n"


def run() -> None:
    started = time.perf_counter()
    cpu_started = time.process_time()
    repo = Path(__file__).resolve().parents[1]
    output = repo / ".venv/preflight/occupancy-estimator-comparison-manual"
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(output)
    source = repo / "data/raw/i_blend"
    discovered = discover_files(source)
    provenance = source_provenance(source, discovered)
    if not provenance["verified_official_i_blend"]:
        raise ValueError("Expected official I-BLEND source provenance")
    config = EnergyMeasurementConfig(
        source_unit=MeasurementUnit.W, semantics=MeasurementSemantics.INSTANTANEOUS_POWER,
        source_column="power", expected_interval_minutes=1,
    )
    cache = Path("data/processed/i_blend")
    cache.mkdir(parents=True)
    cache_id = stable_hash({"sources": provenance["fingerprint"], "measurement": config.to_dict(), "building": "acb", "grid_protocol": "duration-v1"})
    for suffix in (".csv", ".json"):
        cached = repo / cache / f"{cache_id}{suffix}"
        if cached.is_file():
            shutil.copyfile(cached, cache / cached.name)

    table, merged, bounds, _, _ = _prepare_issue_table(
        root=source, building_id="acb", feature_configuration=FeatureConfiguration.ENERGY_ONLY,
        horizon_name="10m", lookback_hours=24, energy_config=config, analysis_period=PERIOD,
    )
    occupancy_source, = (path for path in discovered["occupancy"] if path.stem.lower() == "acb")
    observed = normalize_source(pd.read_csv(occupancy_source), source_kind="occupancy", building_id="acb", timezone="Asia/Kolkata")
    history = observed.set_index("timestamp").occupancy
    history = history.loc[pd.Timestamp(PERIOD[0]):pd.Timestamp(PERIOD[1])]
    issues = pd.DatetimeIndex(table.issue_timestamps)
    targets = pd.DatetimeIndex(table.target_timestamps.iloc[:, 0])
    if issues.has_duplicates or targets.has_duplicates or not ((targets - issues) == STEP).all():
        raise ValueError("Invalid 10-minute energy alignment")
    occ = occupancy_features(history, issues).reset_index(drop=True)
    for key in ESTIMATORS:
        if (occ[f"{key}_source_timestamp"] > issues).any():
            raise ValueError("Occupancy sourced after forecast issue")
    shared = occ[[f"{key}_occupancy_prediction" for key in ESTIMATORS]].notna().all(axis=1)
    partitions = {}
    masks = {}
    for name, mask in zip(("train", "validation", "test"), _partition_masks(table, bounds), strict=True):
        common = mask & shared
        if not common.any():
            raise ValueError(f"Empty common {name} cohort")
        masks[name] = common
        partitions[name] = {
            "energy_eligible_rows": int(mask.sum()), "common_rows": int(common.sum()),
            "first_target_utc": targets[common].min().isoformat(), "last_target_utc": targets[common].max().isoformat(),
            "occupancy_missing_before_match": {key: int(occ.loc[mask, f"{key}_occupancy_prediction"].isna().sum()) for key in ESTIMATORS},
            "E1_fallback_rows": int(occ.loc[common, "E1_used_causal_fallback"].sum()),
            "occupancy_source_age_minutes_max": {
                key: float((issues[common] - pd.DatetimeIndex(occ.loc[common, f"{key}_source_timestamp"])).total_seconds().max() / 60)
                for key in ESTIMATORS
            },
        }
    if not (targets[masks["train"]].max() < targets[masks["validation"]].min() and targets[masks["validation"]].max() < targets[masks["test"]].min()):
        raise ValueError("Target partitions overlap")

    features = {"A": table.features}
    for key in ESTIMATORS:
        features[key] = table.features.assign(future_occupancy=occ[f"{key}_occupancy_prediction"])
    models = {}
    model_notes = {}
    for key, x in features.items():
        model = NormalizedForecaster(RandomForestForecaster(random_state=17, n_jobs=2), list(x), list(table.targets))
        clock = time.perf_counter()
        model.fit(x.loc[masks["train"]].to_numpy(), table.targets.loc[masks["train"]].to_numpy())
        models[key] = model
        model_notes[key] = {"fit_seconds": time.perf_counter() - clock, "parameters": model.model.estimators[0].get_params(), "normalization": model.scaler_metadata()}

    observed_labels = history.where(np.isfinite(history) & (history >= 0))

    def score(name):
        common = masks[name]
        rows = occ.loc[common].copy()
        rows.insert(0, "building_id", "acb")
        rows.insert(1, "issue_timestamp", issues[common])
        rows.insert(2, "target_timestamp", targets[common])
        rows.insert(3, "horizon_step", 1)
        rows.insert(4, "partition", name)
        rows["actual_energy_wh"] = table.targets.loc[common].iloc[:, 0]
        rows["actual_occupancy"] = observed_labels.reindex(targets[common]).to_numpy()
        rows["day_ist"] = targets[common].tz_convert("Asia/Kolkata").date.astype(str)
        for key, model in models.items():
            clock = time.perf_counter()
            rows[f"{key}_energy_wh"] = model.predict(features[key].loc[common].to_numpy())[:, 0]
            model_notes[key][f"{name}_prediction_seconds"] = time.perf_counter() - clock
            if not np.isfinite(rows[f"{key}_energy_wh"]).all():
                raise ValueError(f"Non-finite energy prediction for {key}")
        partitions[name]["metrics"] = evaluate(rows)
        partitions[name]["per_day"] = {day: evaluate(group) for day, group in rows.groupby("day_ist")}
        return rows

    validation = score("validation")
    val_energy = partitions["validation"]["metrics"]["energy_wh"]
    recommended = min(ESTIMATORS, key=lambda key: (val_energy[key]["mae"], val_energy[key]["rmse"], key))
    test = score("test")
    filename = "occupancy-estimator-comparison"
    pd.concat([validation, test], ignore_index=True).to_csv(output / f"{filename}.csv", index=False)
    result = {
        "building": "acb", "analysis_period_ist": PERIOD, "seed": 17, "horizon_minutes": 10, "lookback_hours": 24,
        "split_ratios": [0.70, 0.15, 0.15], "grid_rows": len(merged), "split_boundaries_utc": bounds.to_dict(),
        "weather_and_calendar": "Excluded consistently to preserve the energy-only control",
        "measurement": config.to_dict(), "sources": {"fingerprint": provenance["fingerprint"], "verified_official_i_blend": True, "inputs": [row for row in provenance["files"] if row["modality"] == "energy" or row["path"] == str(occupancy_source.resolve())]},
        "occupancy_provenance": {
            "source": str(occupancy_source), "observations_in_period": len(history),
            "invalid_observations": int((~np.isfinite(history) | (history < 0)).sum()),
            "A": "no occupancy feature", "E1": "observed exact target minus 24 hours or last valid value at/before issue",
            "E2": "last valid observed value at/before issue", "imputation": "none except E1 fallback",
            "availability_assumption": "observation timestamp is availability timestamp; no delivery log",
        },
        "partitions": partitions, "models": model_notes,
        "selection": {"partition": "validation", "criterion": "energy MAE, then energy RMSE, then estimator ID", "recommended": recommended, "baseline_best_on_validation": val_energy["A"]["mae"] < val_energy[recommended]["mae"], "test_scored_after_selection": True},
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "resources": {"wall_seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu_started, "peak_working_set_bytes": peak_working_set()},
    }
    json_dump(result, output / f"{filename}.json")
    (output / "OCCUPANCY_ESTIMATOR_COMPARISON_REPORT.md").write_text(render(result), encoding="utf-8")


if __name__ == "__main__":
    run()
