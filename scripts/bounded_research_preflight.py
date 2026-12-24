"""Run isolated preflight tasks against the verified local I-BLEND sources."""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from campus_forecast.data.loader import OFFICIAL_POWER_COLUMNS, discover_files
from campus_forecast.data.provenance import source_provenance
from campus_forecast.evaluation.metrics import evaluate_point
from campus_forecast.models.energy import DecodeLSTMRegressor
from campus_forecast.schema import (
    EnergyMeasurementConfig,
    FeatureConfiguration,
    MeasurementSemantics,
    MeasurementUnit,
)
from campus_forecast.services import (
    _partition_masks,
    _prepare_issue_table,
    run_probabilistic_experiment,
    run_training_experiment,
    run_transfer_experiment,
)
from campus_forecast.utils import json_dump, stable_hash

SMOKE_PERIOD = ("2016-09-01T00:00:00+05:30", "2016-09-14T23:50:00+05:30")
TRANSFER_PERIOD = ("2017-10-02T00:00:00+05:30", "2017-10-15T23:50:00+05:30")
CONFIGURATIONS = (
    FeatureConfiguration.ENERGY_WEATHER_CALENDAR,
    FeatureConfiguration.PREDICTED_OCCUPANCY,
    FeatureConfiguration.ORACLE_OCCUPANCY,
)
FORECAST_KEYS = ["building_id", "issue_timestamp", "target_timestamp", "horizon_step"]


def peak_working_set() -> int | None:
    if os.name != "nt":
        return None
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]

    class MemoryCounters(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_uint32), ("page_faults", ctypes.c_uint32),
            ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
            ("peak_paged_pool", ctypes.c_size_t), ("paged_pool", ctypes.c_size_t),
            ("peak_nonpaged_pool", ctypes.c_size_t), ("nonpaged_pool", ctypes.c_size_t),
            ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t),
        ]

    counters = MemoryCounters()
    counters.size = ctypes.sizeof(counters)
    if kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.size):
        return counters.peak_working_set
    return None


def align_forecasts(records: dict, output: Path) -> dict:
    tables = []
    for key, record in records.items():
        csv_path = record["model_architecture"]["predictions_path"]
        frame = pd.read_csv(csv_path, usecols=[*FORECAST_KEYS, "actual", "p50"])
        tables.append(frame.set_index(FORECAST_KEYS).rename(columns={"actual": f"actual_{key}", "p50": key}))
    common = pd.concat(tables, join="inner", axis=1).reset_index()
    if common.empty or common.duplicated(FORECAST_KEYS).any():
        raise ValueError("No unique common forecast keys")
    actual = common[f"actual_{next(iter(records))}"]
    for key in records:
        np.testing.assert_allclose(common[f"actual_{key}"], actual, rtol=0, atol=1e-8)
    common["local_day"] = pd.to_datetime(common["target_timestamp"], utc=True).dt.tz_convert("Asia/Kolkata").dt.date
    common.to_csv(output / "matched-predictions.csv", index=False)
    return {
        "common_rows": len(common),
        "metrics": {key: evaluate_point(actual, common[key]) for key in records},
        "per_day": {
            str(day): {key: evaluate_point(frame[f"actual_{key}"], frame[key]) for key in records}
            for day, frame in common.groupby("local_day")
        },
        "record_ids": {key: record["experiment_id"] for key, record in records.items()},
    }


def inspect_cohorts(source: Path, params: dict, output: Path) -> dict:
    aggregate, = discover_files(source)["energy"]
    raw = pd.read_csv(aggregate, usecols=["timestamp", *(col for cols in OFFICIAL_POWER_COLUMNS.values() for col in cols)])
    timestamps = pd.to_datetime(pd.to_numeric(raw.timestamp, errors="raise"), unit="s", utc=True)
    period = timestamps.between("2017-07-24T18:30:00Z", "2017-10-22T18:20:00Z")
    evidence = {
        "wide_rows": len(raw),
        "old_audit_logical_rows": len(raw) * len(OFFICIAL_POWER_COLUMNS),
        "duplicate_wide_timestamps": int(timestamps.duplicated().sum()),
        "approved_period_wide_rows": int(period.sum()),
        "per_building": {
            name: {
                "feeds": feeds,
                "finite_wide_totals": int(np.isfinite(raw[list(feeds)]).all(axis=1).sum()),
                "finite_approved_minute_totals": int((period & np.isfinite(raw[list(feeds)]).all(axis=1)).sum()),
            }
            for name, feeds in OFFICIAL_POWER_COLUMNS.items()
        },
    }
    del raw, timestamps
    json_dump(evidence, output / "denominators.json")
    partitions = {}
    keyed_tables = {}
    for configuration in CONFIGURATIONS:
        table, merged, boundaries, _, _ = _prepare_issue_table(
            root=source, building_id="acb", feature_configuration=configuration,
            horizon_name="10m", lookback_hours=24, energy_config=params["energy_config"],
            analysis_period=SMOKE_PERIOD, occupancy_model_name="seasonal_naive",
        )
        label_sets = []
        keys_by_partition = []
        for mask in _partition_masks(table, boundaries):
            target = table.target_timestamps.loc[mask].iloc[:, 0]
            label_sets.append(set(target))
            keys_by_partition.append(pd.MultiIndex.from_arrays([table.issue_timestamps.loc[mask], target]))
        if any(label_sets[i] & label_sets[j] for i, j in ((0, 1), (1, 2), (0, 2))):
            raise ValueError("Partitions share target timestamps")
        key = configuration.value[0]
        keyed_tables[key] = table.features.set_axis(pd.MultiIndex.from_arrays([table.issue_timestamps, table.target_timestamps.iloc[:, 0]]))
        partitions[key] = {
            "cutoffs": boundaries.to_dict(),
            "grid_rows": len(merged),
            "eligible_issues": [len(index) for index in keys_by_partition],
            "missing_before_imputation": {col: int(merged[col].sum()) for col in merged if col.endswith("__missing")},
            "missing_after_imputation": {col: int(merged[col].isna().sum()) for col in ("occupancy", "temperature_c", "humidity_pct")},
        }
        if key == "C":
            common = keys_by_partition
        else:
            common = [left.intersection(right) for left, right in zip(common, keys_by_partition, strict=True)]
    reference = keyed_tables["C"]
    for key in ("E", "F"):
        pd.testing.assert_frame_equal(reference.loc[common[2]], keyed_tables[key].loc[common[2], reference.columns])
    return {"period": SMOKE_PERIOD, "counts": partitions, "common_issues": [len(index) for index in common], "shared_test_features_equal": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("cohorts", "matched", "transfer", "lstm", "forest24", "probability24"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if not output.is_relative_to(repo / ".venv" / "preflight"):
        parser.error("Use a fresh directory below .venv/preflight")
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(output)
    source = repo / "data/raw/i_blend"
    provenance = source_provenance(source, discover_files(source))
    if not provenance["verified_official_i_blend"]:
        raise ValueError("Official source provenance could not be verified")
    params = dict(
        root=source, dataset_id="i_blend", dataset_version=provenance["fingerprint"],
        lookback_hours=24, random_seed=17,
        analysis_period=TRANSFER_PERIOD if args.task == "transfer" else SMOKE_PERIOD,
        energy_config=EnergyMeasurementConfig(
            source_unit=MeasurementUnit.W, semantics=MeasurementSemantics.INSTANTANEOUS_POWER,
            source_column="power", expected_interval_minutes=1,
        ),
    )
    # Seed only this run's cache. The loader verifies the copied CSV against its manifest.
    cache = Path("data/processed/i_blend")
    cache.mkdir(parents=True)
    for building in OFFICIAL_POWER_COLUMNS if args.task == "transfer" else ("acb",):
        cache_id = stable_hash({
            "sources": provenance["fingerprint"], "measurement": params["energy_config"].to_dict(),
            "building": building, "grid_protocol": "duration-v1",
        })
        for suffix in (".csv", ".json"):
            cached = repo / cache / (cache_id + suffix)
            if cached.is_file():
                shutil.copyfile(cached, cache / cached.name)
    initial_bytes = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    started = time.perf_counter()
    cpu_started = time.process_time()
    if args.task == "cohorts":
        result = inspect_cohorts(source, params, output)
    elif args.task == "transfer":
        records = {}
        for cfg in (FeatureConfiguration.ENERGY_ONLY, FeatureConfiguration.PREDICTED_OCCUPANCY):
            key = cfg.value[0]
            records[key] = run_transfer_experiment(
                **params, target_building="acb", model_name="linear_regression", horizon_name="10m",
                adaptation_days=(1,), feature_configuration=cfg, occupancy_model_name="seasonal_naive",
                experiment_root=output / key / "experiments",
            )
            assert set(records[key]["model_architecture"]["source_buildings"]) == set(OFFICIAL_POWER_COLUMNS) - {"acb"}
        result = align_forecasts(records, output)
    elif args.task == "matched":
        records = {
            cfg.value[0]: run_training_experiment(
                **params, building_id="acb", model_name="random_forest", horizon_name="10m",
                feature_configuration=cfg, occupancy_model_name="seasonal_naive",
                experiment_root=output / cfg.value[0] / "experiments",
            )
            for cfg in CONFIGURATIONS
        }
        result = align_forecasts(records, output)
    elif args.task == "probability24":
        result = run_probabilistic_experiment(
            **params, building_id="acb", horizon_name="24h", feature_configuration=FeatureConfiguration.ENERGY_CALENDAR,
            experiment_root=output / "experiments",
        )
    else:
        result = run_training_experiment(
            **params, building_id="acb", model_name="decode_lstm" if args.task == "lstm" else "random_forest",
            horizon_name="24h", feature_configuration=FeatureConfiguration.ENERGY_ONLY,
            experiment_root=output / "experiments",
        )
        if args.task == "lstm":
            model = DecodeLSTMRegressor.load_checkpoint(result["checkpoint_path"])
            check = model.predict_physical(np.zeros((1, 144, model.input_size), dtype=np.float32))
            assert check.shape == (1, 144) and np.isfinite(check).all()
            result["checkpoint_reload_shape"] = list(check.shape)
    result["runner_wall_seconds"] = time.perf_counter() - started
    result["cpu_seconds"] = time.process_time() - cpu_started
    result["peak_working_set_bytes"] = peak_working_set()
    result["workload_output_bytes"] = sum(path.stat().st_size for path in output.rglob("*") if path.is_file()) - initial_bytes
    json_dump(result, output / "result.json")


if __name__ == "__main__":
    main()
