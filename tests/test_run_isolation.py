"""Results must not overwrite, or be mistaken for, different experiments."""

import json
from dataclasses import replace

import pytest

from campus_forecast.models.probabilistic import QuantileDirectForecaster
from campus_forecast.research import completed_task_is_intact
from campus_forecast.schema import ExperimentRecord, FeatureConfiguration
from campus_forecast.services import _occupancy_identity
from campus_forecast.storage import (
    ExperimentRow,
    db_session,
    init_db,
    persist_result,
    sessions_for_artifacts,
)

RECORD = ExperimentRecord(
    experiment_id="isolated-run",
    dataset_id="fixture",
    dataset_version="fixture",
    building_id="academic",
    train_period={},
    validation_period={},
    test_period={},
    model_name="random_forest",
    model_architecture={},
    hyperparameters={},
    feature_configuration=FeatureConfiguration.ENERGY_ONLY.value,
    input_window_steps=144,
    forecast_horizon_steps=1,
    random_seed=17,
    corruption_configuration={},
)


def test_custom_artifact_folder_never_writes_to_the_configured_database(tmp_path):
    init_db()
    sessions = sessions_for_artifacts(tmp_path / "separate")
    persist_result(RECORD.to_dict(), sessions)
    with sessions() as session:
        assert session.get(ExperimentRow, RECORD.experiment_id) is not None
        session.bind.dispose()
    with db_session() as session:
        assert session.get(ExperimentRow, RECORD.experiment_id) is None


def test_only_learned_predicted_occupancy_changes_the_identity():
    predicted = FeatureConfiguration.PREDICTED_OCCUPANCY
    assert _occupancy_identity(predicted, "seasonal_naive", 17) == {}
    assert _occupancy_identity(FeatureConfiguration.ENERGY_ONLY, "tree", 17) == {}
    assert _occupancy_identity(predicted, "tree", 17) != _occupancy_identity(predicted, "tree", 42)


def test_quantile_backend_is_recorded():
    pytest.importorskip("lightgbm")
    model = QuantileDirectForecaster()
    assert model.backend == "lightgbm"
    model.backend = "sklearn_gradient_boosting"
    assert type(model._factory(0.5)).__name__ == "GradientBoostingRegressor"


def test_resume_reruns_tasks_whose_files_disappeared(tmp_path):
    predictions = tmp_path / "p.csv"
    predictions.write_text("x")
    record = replace(RECORD, model_architecture={"predictions_path": str(predictions)})
    path = tmp_path / f"{RECORD.experiment_id}.json"
    row = {"task": "t", "experiment_id": RECORD.experiment_id, "result": None}
    assert not completed_task_is_intact(row, tmp_path)
    path.write_text(json.dumps(record.to_dict(), default=str))
    assert completed_task_is_intact(row, tmp_path)
    predictions.unlink()
    assert not completed_task_is_intact(row, tmp_path)
