"""Software fixtures only: these tests are not I-BLEND research evidence."""

from __future__ import annotations

import io
import json
import zipfile

import joblib
import numpy as np
import pandas as pd
import pytest

from campus_forecast.data.coverage import coverage_sensitivity, energy_coverage_grid
from campus_forecast.data.download import acquire_i_blend, safe_extract
from campus_forecast.data.units import convert_energy_measurements
from campus_forecast.evaluation.comparison import require_compatible
from campus_forecast.evaluation.explainability import (
    ScenarioRequest,
    explain_checkpoint,
    scenario_prediction,
)
from campus_forecast.evaluation.metrics import block_bootstrap_ci
from campus_forecast.evaluation.statistics import paired_block_comparison
from campus_forecast.exceptions import DataUnavailableError, DataValidationError
from campus_forecast.models.baselines import DecisionTreeForecaster, NormalizedForecaster
from campus_forecast.pipeline.preprocessing import CausalImputer
from campus_forecast.schema import (
    EnergyMeasurementConfig,
    MeasurementSemantics,
    MeasurementUnit,
    SplitBoundaries,
)
from campus_forecast.services import _occupancy_prediction_table, _partition_masks


def _power(minutes, values=None, **options):
    config = EnergyMeasurementConfig(
        source_unit=MeasurementUnit.W,
        semantics=MeasurementSemantics.INSTANTANEOUS_POWER,
        expected_interval_minutes=options.pop("expected_interval_minutes", 1),
        **options,
    )
    frame = pd.DataFrame(
        {
            "timestamp": pd.Timestamp("2024-01-01", tz="UTC")
            + pd.to_timedelta(minutes, unit="min"),
            "building_id": "A",
            "power": values if values is not None else 60.0,
        }
    )
    converted, _ = convert_energy_measurements(frame, config)
    return energy_coverage_grid(converted, config)


def test_full_minute_power_bins_are_complete_and_timestamped_when_available():
    grid = _power(np.arange(21))
    assert grid["energy_wh"].tolist() == [10.0, 10.0]
    assert grid["energy_coverage_percent"].tolist() == [100.0, 100.0]
    assert grid["valid_duration_seconds"].tolist() == [600.0, 600.0]
    assert grid["timestamp"].iloc[0] == pd.Timestamp("2024-01-01 00:10", tz="UTC")


def test_irregular_integration_splits_energy_at_bin_edges():
    grid = _power([9, 11], expected_interval_minutes=2, minimum_coverage=0.1)
    assert grid["calculated_energy"].tolist() == [1.0, 1.0]
    assert grid["energy_completeness"].tolist() == ["partial_accepted", "partial_accepted"]


def test_long_gap_does_not_become_complete_energy_and_threshold_is_explicit():
    grid = _power([0, 1, 2, 3, 4, 5, 6, 7, 8, 30])
    assert grid.iloc[0]["energy_coverage_percent"] == 90
    assert pd.isna(grid.iloc[0]["energy_wh"])
    assert grid.iloc[0]["calculated_energy"] == 9
    assert grid.iloc[1]["energy_coverage_percent"] == 0
    sensitivity = coverage_sensitivity(grid)
    assert sensitivity[0]["accepted_intervals"] > sensitivity[-1]["accepted_intervals"]


def test_missing_and_negative_power_never_contribute_valid_energy():
    grid = _power(np.arange(11), [60, 60, np.nan, -1, 60, 60, 60, 60, 60, 60, 60])
    assert grid.iloc[0]["valid_duration_seconds"] == 480
    assert pd.isna(grid.iloc[0]["energy_wh"])


def test_full_history_imputation_does_not_seed_from_future_training_endpoint():
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="10min", tz="UTC"),
            "occupancy": [np.nan, 5.0, 1000.0],
        }
    )
    transformed = CausalImputer(columns=["occupancy"]).fit(frame).transform(frame)
    assert pd.isna(transformed.occupancy.iloc[0])


def test_tree_training_features_are_expanding_window_out_of_sample():
    timestamps = pd.date_range("2024-01-01", periods=100, freq="10min", tz="UTC")
    frame = pd.DataFrame(
        {"timestamp": timestamps, "building_id": "A", "occupancy": np.arange(100) % 11}
    )
    first = _occupancy_prediction_table(
        frame,
        train_end=timestamps[80],
        horizon_steps=2,
        model_name="tree",
        lookback_steps=3,
        refit_interval_steps=20,
    )
    changed = frame.copy()
    changed.loc[changed.timestamp > timestamps[40], "occupancy"] = 99999
    second = _occupancy_prediction_table(
        changed,
        train_end=timestamps[80],
        horizon_steps=2,
        model_name="tree",
        lookback_steps=3,
        refit_interval_steps=20,
    )
    earlier = first.issue_timestamp <= timestamps[40]
    np.testing.assert_allclose(
        first.loc[earlier, "occupancy_pred"],
        second.loc[second.issue_timestamp <= timestamps[40], "occupancy_pred"],
    )
    fitted = first.dropna(subset=["fit_target_end"])
    assert (fitted.fit_target_end < fitted.issue_timestamp).all()
    assert "expanding_window_tree" in set(first.generation_method)


def test_split_masks_purge_horizons_straddling_boundaries():
    from types import SimpleNamespace

    t = pd.date_range("2024-01-01", periods=12, freq="10min", tz="UTC")
    table = SimpleNamespace(
        issue_timestamps=pd.Series([t[3], t[4], t[7], t[8]]),
        target_timestamps=pd.DataFrame(
            {"h1": [t[4], t[5], t[8], t[9]], "h2": [t[5], t[6], t[9], t[10]]}
        ),
    )
    train, validation, test = _partition_masks(table, SplitBoundaries(t[4], t[8], t[11]))
    assert train.tolist() == [False] * 4
    assert validation.tolist() == [False, True, False, False]
    assert test.tolist() == [False, False, False, True]


def test_normalized_checkpoint_inverse_transforms_and_never_fits_test_extremes(tmp_path):
    x = pd.DataFrame({"energy_wh_lag_0": [10.0, 20.0, 30.0], "future_occupancy_h1": [1, 2, 3]})
    y = pd.DataFrame({"energy_h1": [100.0, 200.0, 300.0]})
    model = NormalizedForecaster(DecisionTreeForecaster(min_samples_split=2), list(x), list(y)).fit(
        x, y
    )
    state = model.scaler_metadata()
    future = x.iloc[[0]].copy()
    future.iloc[0, 0] = 100000
    model.predict(future)
    assert model.scaler_metadata() == state
    assert state["features"]["maximum"]["energy_wh_lag_0"] == 30
    np.testing.assert_allclose(model.predict(x), y)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    np.testing.assert_allclose(joblib.load(path).predict(x), y)
    payload = {
        "model": model,
        "feature_columns": list(x),
        "explanation_features": x,
        "explanation_targets": y,
    }
    explanation = explain_checkpoint(payload)
    assert explanation["feature_importance"]
    assert explanation["permutation"]
    assert explanation["groups"]
    assert explanation["shap"], explanation["limitations"]
    assert (
        scenario_prediction(model, x.iloc[[0]], ScenarioRequest(occupancy_multiplier=2))["label"]
        == "model_based_what_if"
    )


def test_archive_path_traversal_is_rejected_before_any_extraction(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("valid.csv", "a,b\n1,2")
        stream.writestr("../escaped.txt", "bad")
    with pytest.raises(DataValidationError, match="Unsafe"):
        safe_extract(archive, tmp_path / "extracted")
    assert not (tmp_path / "extracted" / "valid.csv").exists()
    assert not (tmp_path / "escaped.txt").exists()


def test_download_failure_writes_a_manifest_and_raises(tmp_path, monkeypatch):
    import campus_forecast.data.download as module

    def unavailable(*args, **kwargs):
        raise OSError("HTTP 403 fixture")

    monkeypatch.setattr(module, "_json", unavailable)
    manifest_path = tmp_path / "download.json"
    with pytest.raises(DataUnavailableError):
        acquire_i_blend(tmp_path / "raw", manifest_path)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == "failed"
    assert "3893581" in manifest["failures"][0]["url"]
    assert manifest["files"] == []


def test_downloader_checks_source_size_md5_and_sha256(tmp_path, monkeypatch):
    import hashlib

    import campus_forecast.data.download as module

    body = b"timestamp,power\n1704067200,60\n"
    source = {
        "id": 11,
        "name": "Academic.csv",
        "download_url": "https://api.figshare.com/file-fixture",
        "size": len(body),
        "computed_md5": hashlib.md5(body).hexdigest(),
    }

    def metadata(url, **kwargs):
        if "/v3/" in url:
            raise OSError("V3 unavailable fixture")
        if "/articles?" in url:
            return [{"id": 99}]
        if "/articles/" in url:
            return {"title": "Energy data", "description": "fixture", "files": [source]}
        return {"id": 3893581}

    monkeypatch.setattr(module, "_json", metadata)
    monkeypatch.setattr(module, "OFFICIAL_ITEMS", (99,))
    monkeypatch.setattr(module, "_open", lambda url: io.BytesIO(body))
    result = acquire_i_blend(tmp_path / "raw", tmp_path / "manifest.json")
    assert result["files"][0]["sha256"] == hashlib.sha256(body).hexdigest()
    assert result["files"][0]["status"] == "verified"
    source["computed_md5"] = "bad"
    with pytest.raises(DataUnavailableError):
        acquire_i_blend(tmp_path / "other", tmp_path / "failed.json")


def test_time_series_statistics_require_blocks_and_preserve_missing_alignment():
    with pytest.raises(ValueError, match="explicit"):
        block_bootstrap_ci([1, 2], [1, 2])
    result = block_bootstrap_ci(
        [1, np.nan, 3, 4], [1, 2, 4, 3], blocks=["a", "a", "b", "b"], repetitions=20
    )
    assert result["repetitions"] == 20
    dates = pd.date_range("2024-01-01", periods=8, freq="D", tz="UTC")
    paired = paired_block_comparison(np.ones(8), np.zeros(8), np.ones(8), dates, repetitions=20)
    assert paired["upper"] == -1


def test_comparison_rejects_different_periods_units_and_features():
    base = {
        "dataset_id": "fixture",
        "building_id": "A",
        "feature_configuration": "A",
        "target_unit": "Wh",
        "forecast_horizon_steps": 1,
        "test_period": {"start": "2024-01-01"},
    }
    require_compatible([base, base.copy()])
    for change in (
        {"target_unit": "kWh"},
        {"feature_configuration": "E"},
        {"test_period": {"start": "2025-01-01"}},
    ):
        with pytest.raises(ValueError):
            require_compatible([base, {**base, **change}])


def test_v3_metadata_uses_fields_and_full_file_endpoint(tmp_path, monkeypatch):
    import hashlib

    import campus_forecast.data.download as module

    body = b"official schema fixture"
    calls = []

    def metadata(url, **kwargs):
        calls.append(url)
        if "/collections/" in url and "/items?" in url:
            return [{"id": 99}]
        if "/collections/" in url:
            return {"id": 3893581}
        if "/files?" in url:
            return [
                {
                    "id": 11,
                    "name": "source.csv",
                    "size": len(body),
                    "computed_md5": hashlib.md5(body).hexdigest(),
                    "download_url": "https://ndownloader.figshare.com/files/11",
                }
            ]
        return {
            "id": 99,
            "fields": {"title": "Occupancy dataset", "description": "Fixture"},
            "files": [],
        }

    monkeypatch.setattr(module, "_json", metadata)
    monkeypatch.setattr(module, "OFFICIAL_ITEMS", (99,))
    monkeypatch.setattr(module, "_open", lambda url: io.BytesIO(body))
    result = acquire_i_blend(tmp_path / "raw", tmp_path / "manifest.json")
    assert result["files"][0]["modality"] == "occupancy"
    assert any("/v3/items/99/files?" in url for url in calls)


def test_seed_groups_distinguish_coverage_corruption_and_measurement():
    from copy import deepcopy

    from campus_forecast.research import experimental_condition

    base = {
        "dataset_id": "fixture",
        "dataset_version": "v1",
        "building_id": "A",
        "model_name": "random_forest",
        "feature_configuration": "C",
        "forecast_horizon_steps": 1,
        "input_window_steps": 6,
        "target_unit": "Wh",
        "random_seed": 17,
        "corruption_configuration": {"seed": 17, "outage_hours": 6},
        "hyperparameters": {"seed": 17},
        "measurement_metadata": {
            "energy_measurement_config": {"minimum_coverage": 1, "source_unit": "W"}
        },
    }
    other = deepcopy(base)
    other["random_seed"] = 42
    other["corruption_configuration"]["seed"] = 42
    other["hyperparameters"]["seed"] = 42
    assert experimental_condition(base) == experimental_condition(other)
    other["corruption_configuration"]["outage_hours"] = 24
    assert experimental_condition(base) != experimental_condition(other)
    other = deepcopy(base)
    other["measurement_metadata"]["energy_measurement_config"]["minimum_coverage"] = 0.9
    assert experimental_condition(base) != experimental_condition(other)


def test_oracle_rejects_imputed_future_labels(regular_frame):
    from campus_forecast.pipeline.features import make_issue_table
    from campus_forecast.schema import FeatureConfiguration

    frame = regular_frame.loc[regular_frame.building_id == "A"].head(20).copy()
    frame["occupancy_observed"] = True
    frame.loc[frame.index[10], "occupancy_observed"] = False
    table = make_issue_table(
        frame,
        configuration=FeatureConfiguration.ORACLE_OCCUPANCY,
        lookback_steps=3,
        horizon_steps=2,
    )
    unobserved_time = frame.timestamp.iloc[10]
    assert not table.target_timestamps.eq(unobserved_time).any().any()


def test_official_power_mapping_requires_both_hostel_feeds(tmp_path):
    from campus_forecast.data.loader import discover_files, read_official_building_power

    energy = tmp_path / "energy"
    energy.mkdir()
    path = energy / "all_buildings_power.csv"
    pd.DataFrame(
        {"timestamp": [1, 61], "Boys_main": [100, 100], "Boys_backup": [20, np.nan]}
    ).to_csv(path, index=False)
    pd.DataFrame({"power": [100]}).to_csv(energy / "boys_hostel_mains.csv", index=False)
    pd.DataFrame({"power": [100]}).to_csv(energy / "transformer_1.csv", index=False)
    [(building, frame)] = read_official_building_power(path, "bh")
    assert building == "bh"
    assert frame.power.iloc[0] == 120
    assert pd.isna(frame.power.iloc[1])
    assert discover_files(tmp_path)["energy"] == [path]


def test_official_weather_and_calendar_local_timestamps(tmp_path):
    from campus_forecast.data.loader import IBlendLoader

    weather = tmp_path / "weather.csv"
    pd.DataFrame(
        {
            "Unnamed: 0": ["2018-03-01 00:00:00"],
            "Airport_temperature": [20],
            "IIITD_temperature": [23.1],
            "IIITD_Humidity": [61.6],
        }
    ).to_csv(weather, index=False)
    result = IBlendLoader().load(weather, source_kind="weather")
    assert result.timestamp.iloc[0] == pd.Timestamp("2018-03-01", tz="Asia/Kolkata")
    assert result.temperature_c.iloc[0] == 23.1
    calendar = tmp_path / "calender_year_2017_.csv"
    pd.DataFrame({"Date": ["2017-01-01"], "working_day": [0], "activity": ["L"]}).to_csv(
        calendar, index=False
    )
    result = IBlendLoader().load(calendar, source_kind="calendar")
    assert result.high_activity.iloc[0] == 0


def test_noaa_weather_qc_units_duplicates_and_derived_humidity(tmp_path):
    from campus_forecast.data.weather import read_noaa_weather

    path = tmp_path / "42181099999.csv"
    pd.DataFrame(
        {
            "STATION": ["42181099999"] * 4,
            "DATE": [
                "2014-01-01T00:00:00",
                "2014-01-01T00:00:00",
                "2014-01-01T00:30:00",
                "2014-01-01T01:00:00",
            ],
            "TMP": ["+0200,1", "+0210,1", "+0250,3", "+9999,9"],
            "DEW": ["+0200,1", "+0200,1", "+0200,1", "+9999,9"],
            "REPORT_TYPE": ["FM-15", "FM-12", "FM-15", "FM-15"],
        }
    ).to_csv(path, index=False)
    frame = read_noaa_weather(path)
    assert len(frame) == 3
    assert frame.temperature_c.iloc[0] == 20
    assert frame.humidity_pct.iloc[0] == 100
    assert frame.temperature_c.iloc[1:].isna().all()
    assert frame.humidity_pct.iloc[1:].isna().all()
    assert frame.timestamp.iloc[0] == pd.Timestamp("2014-01-01", tz="UTC")


def test_day_blocks_accepts_persisted_csv_series():
    from campus_forecast.evaluation.metrics import day_blocks

    assert day_blocks(pd.Series(["2014-10-01T01:00:00Z", "2014-10-01T02:00:00Z"])).tolist() == [
        "2014-10-01",
        "2014-10-01",
    ]


def test_processed_energy_cache_respects_units_and_detects_modification(tmp_path, monkeypatch):
    from dataclasses import replace

    from campus_forecast.services import load_dataset_directory

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data/raw/i_blend"
    (root / "energy").mkdir(parents=True)
    pd.DataFrame({"timestamp": 1704067200 + np.arange(21) * 60, "Academic": 60.0}).to_csv(
        root / "energy/all_buildings_power.csv", index=False
    )
    config = EnergyMeasurementConfig(
        source_unit=MeasurementUnit.W,
        semantics=MeasurementSemantics.INSTANTANEOUS_POWER,
        source_column="power",
        expected_interval_minutes=1,
    )
    original = load_dataset_directory(root, building_id="acb", energy_config=config)["energy"]
    cache = next((tmp_path / "data/processed/i_blend").glob("*.csv"))
    cache.write_text("modified fixture")
    restored = load_dataset_directory(root, building_id="acb", energy_config=config)["energy"]
    np.testing.assert_allclose(original.energy_wh, restored.energy_wh)
    kwh = load_dataset_directory(
        root, building_id="acb", energy_config=replace(config, target_unit=MeasurementUnit.KWH)
    )["energy"]
    np.testing.assert_allclose(original.energy_wh / 1000, kwh.energy_kwh)


def test_shared_period_uses_availability_without_model_scores(regular_frame):
    from campus_forecast.research import select_shared_period

    frame = regular_frame.copy()
    sources = {
        "energy": frame[["timestamp", "building_id", "energy_wh"]],
        "occupancy": frame[["timestamp", "building_id", "occupancy"]],
        "weather": frame.loc[
            frame.building_id == "A", ["timestamp", "temperature_c", "humidity_pct"]
        ],
        "calendar": frame.loc[
            frame.building_id == "A", ["timestamp", "working_day", "high_activity"]
        ],
    }
    config = EnergyMeasurementConfig(
        source_unit=MeasurementUnit.WH,
        semantics=MeasurementSemantics.INTERVAL_ENERGY,
        source_column="energy_wh",
        expected_interval_minutes=10,
    )
    first = select_shared_period(sources, config, days=1)
    sources["energy"] = sources["energy"].assign(energy_wh=999999.0)
    assert select_shared_period(sources, config, days=1) == first
    assert pd.Timestamp(first[1]) - pd.Timestamp(first[0]) == pd.Timedelta(days=1, minutes=-10)
