from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import campus_forecast.services as services_module
from campus_forecast.api.main import app
from campus_forecast.data.audit import audit_directory
from campus_forecast.data.loader import discover_files
from campus_forecast.evaluation.robustness import CorruptionConfig
from campus_forecast.schema import (
    EnergyMeasurementConfig,
    ExperimentRecord,
    FeatureConfiguration,
    ImputationStrategy,
    MeasurementSemantics,
    MeasurementUnit,
)
from campus_forecast.services import (
    run_occupancy_experiment,
    run_probabilistic_experiment,
    run_robustness_experiment,
    run_training_experiment,
    run_transfer_experiment,
)
from campus_forecast.storage import ExperimentRow, db_session, persist_result

TEST_ENERGY_CONFIG = EnergyMeasurementConfig(
    source_unit=MeasurementUnit.W,
    semantics=MeasurementSemantics.INSTANTANEOUS_POWER,
    expected_interval_minutes=10,
)


def _write_dataset(root) -> None:
    timestamps = pd.date_range("2024-01-01", periods=10 * 144, freq="10min", tz="UTC")
    energy = pd.DataFrame(
        {
            "timestamp": timestamps,
            "Power (watts)": 200 + np.sin(np.arange(len(timestamps)) / 20),
        }
    )
    occupancy = pd.DataFrame(
        {
            "timestamp": timestamps,
            "Occupancy": 20 + np.arange(len(timestamps)) % 10,
        }
    )
    weather = pd.DataFrame(
        {
            "timestamp": timestamps[::3],
            "Temperature": 25 + np.sin(np.arange(len(timestamps[::3])) / 10),
            "Humidity": 55,
        }
    )
    calendar = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC"),
            "working_day": [
                1 if day.dayofweek < 5 else 0 for day in pd.date_range("2024-01-01", periods=10)
            ],
            "high_activity": 1,
        }
    )
    (root / "energy").mkdir()
    (root / "occupancy").mkdir()
    energy.to_csv(root / "energy" / "Academic.csv", index=False)
    occupancy.to_csv(root / "occupancy" / "Academic.csv", index=False)
    energy.assign(**{"Power (watts)": energy["Power (watts)"] + 35}).to_csv(
        root / "energy" / "Library.csv", index=False
    )
    occupancy.to_csv(root / "occupancy" / "Library.csv", index=False)
    weather.to_csv(root / "weather.csv", index=False)
    calendar.to_csv(root / "calendar.csv", index=False)


def test_directory_discovery_uses_modality_directories(tmp_path) -> None:
    _write_dataset(tmp_path)
    discovered = discover_files(tmp_path)
    assert discovered["energy"][0].name == "Academic.csv"
    assert discovered["occupancy"][0].name == "Academic.csv"
    audit = audit_directory(tmp_path)
    assert audit["coverage_by_kind"]["energy"]["rows"] > 0
    assert audit["coverage_by_kind"]["energy"]["buildings"] == ["academic", "library"]


def test_real_service_path_persists_actual_run_metadata(tmp_path) -> None:
    _write_dataset(tmp_path)
    result = run_training_experiment(
        root=tmp_path,
        dataset_id="fixture_dataset",
        dataset_version="fixture-v1",
        building_id="academic",
        model_name="linear_regression",
        horizon_name="1h",
        lookback_hours=1,
        feature_configuration=FeatureConfiguration.ENERGY_CALENDAR,
        random_seed=3,
        energy_config=TEST_ENERGY_CONFIG,
        experiment_root=tmp_path / "experiments",
    )
    assert result["status"] == "completed"
    assert result["data_is_demo"] is False
    assert "horizon_1_mae" in result["metrics"]


def test_api_health_and_path_validation() -> None:
    with TestClient(app) as client:
        response = client.get("/api/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        openapi = client.get("/openapi.json").json()
        assert "/api/energy/predict" in openapi["paths"]
        assert "/api/scenarios" in openapi["paths"]
        rejected = client.post(
            "/api/datasets/audit",
            json={"root_path": "C:/outside", "dataset_id": "outside", "dataset_version": "x"},
        )
        assert rejected.status_code == 400
        missing_measurement = client.post(
            "/api/energy/predict",
            json={"dataset_id": "not_registered", "building_id": "academic"},
        )
        assert missing_measurement.status_code == 422
        assert "EnergyMeasurementConfig" in missing_measurement.json()["detail"]


def test_energy_prediction_requires_diagnostic_flag_for_oracle_features() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/energy/predict",
            json={
                "dataset_id": "not_registered",
                "building_id": "academic",
                "feature_configuration": FeatureConfiguration.ORACLE_OCCUPANCY.value,
                "occupancy_mode": "predicted",
                "energy_measurement": {
                    "source_unit": MeasurementUnit.W.value,
                    "semantics": MeasurementSemantics.INSTANTANEOUS_POWER.value,
                    "expected_interval_minutes": 10,
                },
            },
        )
    assert response.status_code == 422
    assert response.json()["detail"] == "Oracle occupancy is diagnostic-only"


def test_invalid_preview_rolls_back_experiment() -> None:
    record = ExperimentRecord(
        experiment_id="invalid-preview-rollback-test",
        dataset_id="fixture",
        dataset_version="fixture",
        building_id="academic",
        train_period={},
        validation_period={},
        test_period={},
        model_name="random_forest",
        model_architecture={"forecast_preview": [{"issue_timestamp": "invalid"}]},
        hyperparameters={},
        feature_configuration=FeatureConfiguration.ENERGY_ONLY.value,
        input_window_steps=144,
        forecast_horizon_steps=1,
        random_seed=17,
        corruption_configuration={},
    )
    with pytest.raises(ValueError, match="Invalid isoformat"):
        persist_result(record.to_dict())
    with db_session() as session:
        assert session.get(ExperimentRow, record.experiment_id) is None


def test_probabilistic_service_calibrates_on_validation_only(tmp_path) -> None:
    _write_dataset(tmp_path)
    result = run_probabilistic_experiment(
        root=tmp_path,
        dataset_id="fixture_probabilistic",
        dataset_version="fixture-v1",
        building_id="academic",
        horizon_name="10m",
        lookback_hours=1,
        feature_configuration=FeatureConfiguration.ENERGY_CALENDAR,
        random_seed=4,
        energy_config=TEST_ENERGY_CONFIG,
        experiment_root=tmp_path / "experiments",
    )
    assert result["model_name"] == "quantile_direct_conformal"
    assert result["model_architecture"]["calibration"] == "split_conformal_on_validation_only"
    assert "horizon_1_interval_coverage_80" in result["metrics"]


def test_occupancy_stage_is_evaluated_separately(tmp_path) -> None:
    _write_dataset(tmp_path)
    result = run_occupancy_experiment(
        root=tmp_path,
        dataset_id="fixture_occupancy",
        dataset_version="fixture-v1",
        building_id="academic",
        horizon_name="1h",
        random_seed=8,
        experiment_root=tmp_path / "experiments",
    )
    assert result["model_name"] == "seasonal_naive_occupancy"
    assert "horizon_1_mae" in result["metrics"]


def test_tree_occupancy_service_is_evaluated_out_of_sample(tmp_path) -> None:
    _write_dataset(tmp_path)
    result = run_occupancy_experiment(
        root=tmp_path,
        dataset_id="fixture_occupancy_tree",
        dataset_version="fixture-v1",
        building_id="academic",
        horizon_name="1h",
        random_seed=9,
        model_name="tree",
        lookback_hours=1,
        experiment_root=tmp_path / "experiments",
    )
    assert result["model_name"] == "tree_occupancy"
    assert result["model_architecture"]["family"] == "hist_gradient_boosting"
    assert "horizon_6_mae" in result["metrics"]


def test_decode_lstm_service_wiring_uses_validation_and_sequence_output(
    tmp_path, monkeypatch
) -> None:
    _write_dataset(tmp_path)

    class FakeSequenceModel:
        cell = "lstm"
        hidden_size = 32
        dense_units = 5
        history = [{"epoch": 1, "train_loss": 1.0, "validation_loss": 1.1}]
        checkpoint_path = None

        def fit(self, features, targets, *, validation=None):
            assert features.ndim == 3
            assert validation is not None
            assert validation[0].ndim == 3
            self.horizon_steps = targets.shape[1]
            return self

        def predict(self, features):
            return np.zeros((len(features), self.horizon_steps), dtype=float)

    monkeypatch.setattr(
        services_module,
        "_model_for_name",
        lambda name, random_seed: (FakeSequenceModel(), "decode_lstm"),
    )
    result = run_training_experiment(
        root=tmp_path,
        dataset_id="fixture_lstm_wiring",
        dataset_version="fixture-v1",
        building_id="academic",
        model_name="decode_lstm",
        horizon_name="10m",
        lookback_hours=1,
        feature_configuration=FeatureConfiguration.ENERGY_CALENDAR,
        random_seed=10,
        energy_config=TEST_ENERGY_CONFIG,
        experiment_root=tmp_path / "experiments",
    )
    assert result["model_name"] == "decode_lstm"
    assert result["model_architecture"]["family"] == "pytorch_sequence"
    assert result["model_architecture"]["validation_checkpoint_selection"] is True


def test_robustness_service_records_clean_and_corrupted_metrics(tmp_path) -> None:
    _write_dataset(tmp_path)
    result = run_robustness_experiment(
        root=tmp_path,
        dataset_id="fixture_robustness",
        dataset_version="fixture-v1",
        building_id="academic",
        model_name="linear_regression",
        horizon_name="10m",
        lookback_hours=1,
        feature_configuration=FeatureConfiguration.ENERGY_WEATHER_CALENDAR,
        corruption=CorruptionConfig(seed=5, weather_missing_percent=20),
        imputation_strategy=ImputationStrategy.CAUSAL,
        random_seed=5,
        energy_config=TEST_ENERGY_CONFIG,
        experiment_root=tmp_path / "experiments",
    )
    assert "clean_horizon_1_mae" in result["metrics"]
    assert "corrupted_horizon_1_mae" in result["metrics"]
    assert "horizon_1_mae_degradation_percent" in result["metrics"]
    assert pd.Timestamp(result["test_period"]["start"]) == pd.Timestamp(
        result["validation_period"]["end"]
    ) + pd.Timedelta(minutes=10)
    exposure = result["corruption_configuration"]["realized_exposure"]
    assert exposure["test_robustness_exposure"]
    assert exposure["affected_test_issues"] > 0
    assert exposure["matched_test_issues"] == result["corruption_configuration"]["clean_test_rows"]
    assert (
        pd.read_csv(result["model_architecture"]["clean_predictions_path"]).shape[0]
        == exposure["matched_test_targets"]
    )


def test_outage_is_exposed_in_test_features(tmp_path):
    _write_dataset(tmp_path)
    result = run_robustness_experiment(
        root=tmp_path,
        dataset_id="fixture",
        dataset_version="fixture-v1",
        building_id="academic",
        model_name="linear_regression",
        horizon_name="10m",
        lookback_hours=1,
        feature_configuration=FeatureConfiguration.ENERGY_WEATHER_CALENDAR,
        corruption=CorruptionConfig(
            seed=17, outage_hours=6, outage_column_groups=("temperature_c", "humidity_pct")
        ),
        imputation_strategy=ImputationStrategy.CAUSAL,
        random_seed=17,
        energy_config=TEST_ENERGY_CONFIG,
        experiment_root=tmp_path / "experiments",
    )
    exposure = result["corruption_configuration"]["realized_exposure"]
    assert exposure["changed_test_sensor_cells"]["temperature_c"] == 36
    assert exposure["affected_test_issues"] > 0


def test_transfer_service_runs_zero_shot_and_few_shot_plan(tmp_path) -> None:
    _write_dataset(tmp_path)
    result = run_transfer_experiment(
        root=tmp_path,
        dataset_id="fixture_transfer",
        dataset_version="fixture-v1",
        target_building="academic",
        model_name="linear_regression",
        horizon_name="10m",
        lookback_hours=1,
        feature_configuration=FeatureConfiguration.ENERGY_CALENDAR,
        adaptation_days=(1, 3),
        random_seed=6,
        energy_config=TEST_ENERGY_CONFIG,
        experiment_root=tmp_path / "experiments",
    )
    assert result["model_name"] == "transfer_linear_regression"
    assert any(row["setting"] == "zero_shot" for row in result["transfer_rows"])
    one_day = next(
        row for row in result["transfer_rows"] if row["setting"] == "few_shot" and row["days"] == 1
    )
    assert one_day["adaptation_windows"] == 145
    assert pd.Timestamp(one_day["historical_context_start"]) < pd.Timestamp(
        one_day["adaptation_start"]
    )
    assert pd.Timestamp(one_day["adaptation_label_start"]) >= pd.Timestamp(
        one_day["adaptation_start"]
    )
    assert pd.Timestamp(one_day["adaptation_end"]) < pd.Timestamp(one_day["evaluation_start"])


def test_explicit_period_preserves_split_boundaries_across_feature_sets(tmp_path):
    _write_dataset(tmp_path)
    weather = pd.read_csv(tmp_path / "weather.csv").iloc[60:]
    weather.to_csv(tmp_path / "weather.csv", index=False)
    boundaries = []
    for features in (
        FeatureConfiguration.ENERGY_ONLY,
        FeatureConfiguration.ENERGY_WEATHER_CALENDAR,
        FeatureConfiguration.PREDICTED_OCCUPANCY,
        FeatureConfiguration.ORACLE_OCCUPANCY,
    ):
        _, _, split, _, _ = services_module._prepare_issue_table(
            root=tmp_path,
            building_id="academic",
            feature_configuration=features,
            horizon_name="10m",
            lookback_hours=1,
            energy_config=TEST_ENERGY_CONFIG,
            analysis_period=("2024-01-01T00:00:00+00:00", "2024-01-10T23:50:00+00:00"),
        )
        boundaries.append(split)
    assert all(value == boundaries[0] for value in boundaries)


def test_study_endpoint_reports_missing_stages_as_null(tmp_path, monkeypatch) -> None:
    from campus_forecast.api import main

    monkeypatch.setattr(main.settings, "study_evidence_root", tmp_path)
    (tmp_path / "selection.json").write_text('{"status": "frozen"}')
    body = TestClient(app).get("/api/study").json()
    assert body == {
        "selection": {"status": "frozen"},
        "validation": None,
        "test": None,
        "transfer": None,
    }


def test_study_endpoint_scales_transfer_errors_by_the_better_simple_rule(
    tmp_path, monkeypatch
) -> None:
    from campus_forecast.api import main

    monkeypatch.setattr(main.settings, "study_evidence_root", tmp_path)
    (tmp_path / "test-scores.csv").write_text(
        "building,horizon,model,mae\nacb,1h,persistence,10\nacb,1h,seasonal_naive,20\n"
        "acb,1h,lightgbm,1\n"
    )
    (tmp_path / "transfer-test-scores.csv").write_text(
        "building,horizon,features,days,setting,mae\nacb,1h,C,0,zero_shot,9\n"
        "acb,1h,E1,0,zero_shot,12\n"
    )
    rows = TestClient(app).get("/api/study").json()["transfer"]
    assert [(row["occupancy"], row["mae_ratio"]) for row in rows] == [(False, 0.9), (True, 1.2)]


def test_only_models_saved_by_the_installed_version_are_offered(tmp_path) -> None:
    import sklearn

    from campus_forecast.api.main import _model_usable

    saved = tmp_path / "model.joblib"
    saved.write_bytes(b"x")

    def usable(version, path=saved):
        return _model_usable(
            {"model_architecture": {"sklearn_version": version}, "checkpoint_path": str(path)}
        )

    assert usable(sklearn.__version__)
    assert not usable("0.0.1")
    assert not usable(None)
    assert not usable(sklearn.__version__, tmp_path / "missing.joblib")
    assert not _model_usable(None)


def test_spread_sample_covers_the_whole_period() -> None:
    sample = services_module.spread_sample(pd.DataFrame({"x": range(1000)}))
    assert len(sample) == 64
    assert sample["x"].iloc[0] == 0 and sample["x"].iloc[-1] == 999
    assert len(services_module.spread_sample(pd.DataFrame({"x": range(5)}))) == 5


MEASUREMENT = {
    "source_unit": "W",
    "semantics": "instantaneous_power",
    "expected_interval_minutes": 10,
}


def test_dashboard_runs_never_reach_the_study_test_period(monkeypatch) -> None:
    from campus_forecast.api import main

    calls = {}

    def record(name):
        def run(**kwargs):
            calls[name] = kwargs
            raise RuntimeError("stop before training")

        return run

    for name in (
        "run_training_experiment",
        "run_probabilistic_experiment",
        "run_occupancy_experiment",
        "run_robustness_experiment",
        "run_transfer_experiment",
    ):
        monkeypatch.setattr(main, name, record(name))
    monkeypatch.setattr(
        services_module, "run_leave_one_building_out_suite", record("suite"), raising=True
    )
    session = db_session()
    upsert = main.upsert_dataset
    upsert(
        session, dataset_id="i_blend", identifier="x", version="v7", root_path=".", audit={}
    )
    session.close()
    body = {"dataset_id": "i_blend", "building_id": "acb", "energy_measurement": MEASUREMENT}
    transfer = body | {"target_building": "acb", "feature_configuration": "B_energy_calendar"}
    client = TestClient(app)
    for path, payload in (
        ("/api/energy/predict", body),
        ("/api/experiments/probabilistic", body),
        ("/api/occupancy/train", body),
        ("/api/experiments/robustness", body),
        ("/api/experiments/transfer", transfer),
        ("/api/experiments/transfer", transfer | {"all_folds": True}),
    ):
        response = client.post(path, json=payload)
        assert response.status_code == 200, (path, response.text)
    assert len(calls) == 6
    for name, kwargs in calls.items():
        end = pd.Timestamp(kwargs["analysis_period"][1])
        assert end < pd.Timestamp("2017-07-25", tz="Asia/Kolkata"), name
        assert kwargs["dataset_version"] == "v7", name


def test_long_random_forests_are_refused_before_they_exhaust_memory() -> None:
    client = TestClient(app)
    body = {
        "building_id": "acb",
        "model_name": "random_forest",
        "horizon": "24h",
        "energy_measurement": MEASUREMENT,
    }
    for path in ("/api/energy/predict", "/api/experiments/run", "/api/experiments/robustness"):
        response = client.post(path, json=body)
        assert response.status_code == 422
        assert "LightGBM" in response.json()["detail"]


def test_auditing_again_keeps_the_dataset_version(tmp_path, monkeypatch) -> None:
    from campus_forecast.api import main

    monkeypatch.setattr(main.settings, "data_root", tmp_path)
    monkeypatch.setattr(main.settings, "artifact_root", tmp_path / "artifacts")
    source = tmp_path / "source"
    source.mkdir()
    _write_dataset(source)
    client = TestClient(app)
    body = {"root_path": str(source), "dataset_id": "kept", "energy_measurement": MEASUREMENT}
    assert client.post("/api/datasets/audit", json=body | {"dataset_version": "v1"}).is_success
    assert client.post("/api/datasets/audit", json=body).is_success
    saved = next(row for row in client.get("/api/datasets").json() if row["dataset_id"] == "kept")
    assert saved["version"] == "v1"


def test_experiments_run_one_at_a_time() -> None:
    import threading
    import time

    from campus_forecast.api.jobs import Job, JobStore

    store, active, most = JobStore(), [], []

    def task():
        active.append(1)
        most.append(len(active))
        time.sleep(0.02)
        active.pop()

    for name in "abc":
        store._jobs[name] = Job(job_id=name)
    threads = [threading.Thread(target=store._run, args=(name, task)) for name in "abc"]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert max(most) == 1
    assert all(store.as_dict(name)["status"] == "completed" for name in "abc")


def test_linear_steps_fitted_together_match_separate_fits() -> None:
    from sklearn.linear_model import LinearRegression

    from campus_forecast.models.baselines import sklearn_model_suite

    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(200, 6)), rng.normal(size=(200, 4))
    model = sklearn_model_suite(random_state=0)["linear_regression"].fit(x, y)
    separate = [LinearRegression().fit(x, y[:, step]).predict(x) for step in range(4)]
    np.testing.assert_allclose(model.predict(x), np.column_stack(separate))


def test_day_ahead_quantile_run_is_refused() -> None:
    body = {"building_id": "acb", "horizon": "24h", "energy_measurement": MEASUREMENT}
    response = TestClient(app).post("/api/experiments/probabilistic", json=body)
    assert response.status_code == 422
    assert "432 models" in response.json()["detail"]


def test_experiment_list_leaves_out_details_but_keeps_what_pages_use() -> None:
    from campus_forecast.api.main import _list_metadata

    saved = {
        "target_unit": "Wh",
        "measurement_metadata": {"source_provenance": {"files": []}, "occupancy_model": "tree"},
        "model_architecture": {"feature_columns": ["a"], "forecast_preview": [1]},
    }
    assert _list_metadata(saved) == {
        "target_unit": "Wh",
        "measurement_metadata": {"occupancy_model": "tree"},
        "model_architecture": {"forecast_preview": [1]},
    }
    assert "source_provenance" in saved["measurement_metadata"]
    assert _list_metadata(None) == {}
