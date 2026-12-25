"""FastAPI entry point for the campus forecasting platform."""

from __future__ import annotations

import json
from contextlib import suppress
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib  # noqa: F401  loaded at startup: first use inside a request could stall
import pandas as pd
import sklearn.ensemble  # noqa: F401
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi import Path as ApiPath
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import text

from campus_forecast.api.jobs import JobStore
from campus_forecast.api.schemas import (
    AuditRequest,
    CompareRequest,
    ExperimentRunRequest,
    ForecastRequest,
    JobResponse,
    JobStatusResponse,
    ReportRequest,
    RobustnessRequest,
    ScenarioRunRequest,
    TrainRequest,
    TransferRequest,
)
from campus_forecast.config import get_settings
from campus_forecast.data.audit import audit_directory
from campus_forecast.evaluation.explainability import (
    ScenarioRequest as DomainScenarioRequest,
)
from campus_forecast.evaluation.explainability import (
    scenario_prediction,
)
from campus_forecast.evaluation.robustness import CorruptionConfig
from campus_forecast.exceptions import CampusForecastError
from campus_forecast.reporting import generate_html_report
from campus_forecast.schema import FeatureConfiguration, ImputationStrategy
from campus_forecast.services import (
    run_occupancy_experiment,
    run_probabilistic_experiment,
    run_robustness_experiment,
    run_training_experiment,
    run_transfer_experiment,
)
from campus_forecast.storage import (
    DatasetRow,
    ExperimentRow,
    ForecastRow,
    db_session,
    init_db,
    list_experiment_rows,
    persist_result,
    upsert_dataset,
)
from campus_forecast.utils import json_dump

with suppress(ImportError):  # optional; explanations report it when missing
    import shap  # noqa: F401

settings = get_settings()
settings.ensure_directories()
init_db()
jobs = JobStore()

app = FastAPI(
    title="Campus Energy Forecasting Platform",
    description=(
        "Research API for leakage-safe occupancy-aware probabilistic multi-horizon "
        "building energy forecasting."
    ),
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _safe_path(raw_path: str) -> Path:
    root = settings.data_root.resolve()
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    candidate = candidate.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail="Dataset path must be inside the configured data root"
        ) from exc
    return candidate


def _dataset_or_404(session, dataset_id: str) -> DatasetRow:
    dataset = session.get(DatasetRow, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail=f"Dataset not registered: {dataset_id}")
    return dataset


def _job_response(job, message: str) -> JobResponse:
    return JobResponse(job_id=job.job_id, status=job.status, message=message)


def _energy_config(request: Any):
    measurement = getattr(request, "energy_measurement", None)
    return measurement.to_domain() if measurement is not None else None


def _require_energy_measurement(request: Any) -> None:
    if getattr(request, "energy_measurement", None) is None:
        raise HTTPException(
            status_code=422,
            detail=(
                "EnergyMeasurementConfig is required for energy experiments; "
                "declare source unit, semantics, target unit and interval policy explicitly."
            ),
        )


# Runs started from the dashboard use an earlier period, so a click can neither score
# on the study's one-time October 2017 test period nor load four years of data at once.
EXPLORATION_PERIOD = ("2016-08-01T00:00:00+05:30", "2016-09-30T23:50:00+05:30")


QUANTILE_MODELS = {"quantile", "quantile_direct", "lightgbm_quantile"}


def _run_scope(dataset_id: str) -> dict[str, Any]:
    return {
        "experiment_root": settings.artifact_root / "experiments",
        "analysis_period": EXPLORATION_PERIOD if dataset_id == "i_blend" else None,
    }


def _reject_oversized_run(model_name: str, horizon: str) -> None:
    """Stop runs that would exhaust memory or block the one-at-a-time queue."""
    if model_name.lower() in QUANTILE_MODELS and horizon == "24h":
        raise HTTPException(
            status_code=422,
            detail=(
                "A 24-hour quantile forecast trains 432 models and would block other runs. "
                "Choose a shorter forecast."
            ),
        )
    if model_name.lower() in {"random_forest", "forest", "rf"} and horizon in {"6h", "24h"}:
        raise HTTPException(
            status_code=422,
            detail="Random Forest needs too much memory beyond 1 hour ahead. Choose LightGBM.",
        )


def _run_and_persist(task) -> dict[str, Any]:
    result = task()
    persist_result(result)
    return result


@app.get("/api/health")
def health() -> dict[str, str]:
    session = db_session()
    try:
        session.execute(text("SELECT 1"))
    finally:
        session.close()
    return {"status": "ok", "environment": settings.app_env, "version": app.version}


@app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
def get_job(job_id: str) -> JobStatusResponse:
    try:
        return JobStatusResponse(**jobs.as_dict(job_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc


@app.get("/api/datasets")
def list_datasets() -> list[dict[str, Any]]:
    session = db_session()
    try:
        rows = session.query(DatasetRow).order_by(DatasetRow.created_at.desc()).all()
        return [
            {
                "dataset_id": row.dataset_id,
                "identifier": row.identifier,
                "version": row.version,
                "root_path": row.root_path,
                "audit": row.audit,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in rows
        ]
    finally:
        session.close()


@app.post("/api/datasets/audit")
def audit_dataset(request: AuditRequest) -> dict[str, Any]:
    root = _safe_path(request.root_path)
    try:
        result = audit_directory(
            root,
            max_file_bytes=settings.max_upload_bytes,
            energy_config=_energy_config(request),
        )
    except (FileNotFoundError, CampusForecastError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    audit_path = settings.reports_dir / f"{request.dataset_id}-data-availability.json"
    json_dump(result, audit_path)
    session = db_session()
    try:
        known = session.get(DatasetRow, request.dataset_id)
        version_label = request.dataset_version
        if version_label == "unknown" and known is not None:
            version_label = known.version  # auditing again must not relabel saved experiments
        upsert_dataset(
            session,
            dataset_id=request.dataset_id,
            identifier="I-BLEND" if request.dataset_id == "i_blend" else request.dataset_id,
            version=version_label,
            root_path=str(root),
            audit=result,
        )
    finally:
        session.close()
    return {"dataset_id": request.dataset_id, "audit_path": str(audit_path), **result}


@app.get("/api/buildings")
def list_buildings() -> list[dict[str, Any]]:
    session = db_session()
    try:
        result: dict[str, dict[str, Any]] = {}
        for dataset in session.query(DatasetRow).all():
            coverage = (dataset.audit or {}).get("coverage_by_kind", {})
            for building in coverage.get("energy", {}).get("buildings", []):
                result.setdefault(
                    building,
                    {
                        "building_id": building,
                        "name": building,
                        "category": "unknown",
                        "datasets": [],
                    },
                )
                result[building]["datasets"].append(dataset.dataset_id)
        return sorted(result.values(), key=lambda value: value["building_id"])
    finally:
        session.close()


@app.get("/api/buildings/{building_id}/summary")
def building_summary(building_id: str = ApiPath(min_length=1, max_length=128)) -> dict[str, Any]:
    session = db_session()
    try:
        summaries = []
        for dataset in session.query(DatasetRow).all():
            audit = dataset.audit or {}
            matching = [
                report
                for report in audit.get("reports", [])
                if building_id in report.get("buildings", [])
            ]
            if matching:
                summaries.append({"dataset_id": dataset.dataset_id, "reports": matching})
        if not summaries:
            raise HTTPException(status_code=404, detail=f"Building not found: {building_id}")
        return {"building_id": building_id, "summaries": summaries}
    finally:
        session.close()


def _training_task(request: TrainRequest, dataset: DatasetRow) -> dict[str, Any]:
    if request.model_name.lower() in QUANTILE_MODELS:
        return run_probabilistic_experiment(
            **_run_scope(dataset.dataset_id),
            root=dataset.root_path,
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            building_id=request.building_id,
            horizon_name=request.horizon,
            lookback_hours=request.lookback_hours,
            feature_configuration=request.feature_configuration,
            random_seed=request.random_seed,
            energy_config=_energy_config(request),
            occupancy_model_name=request.occupancy_model_name,
        )
    return run_training_experiment(
        **_run_scope(dataset.dataset_id),
        root=dataset.root_path,
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.version,
        building_id=request.building_id,
        model_name=request.model_name,
        horizon_name=request.horizon,
        lookback_hours=request.lookback_hours,
        feature_configuration=request.feature_configuration,
        random_seed=request.random_seed,
        energy_config=_energy_config(request),
        occupancy_model_name=request.occupancy_model_name,
    )


def _submit_training(background_tasks: BackgroundTasks, request: TrainRequest, kind: str):
    _reject_oversized_run(request.model_name, request.horizon)
    session = db_session()
    try:
        dataset = _dataset_or_404(session, request.dataset_id)
        job = jobs.submit(
            background_tasks,
            lambda: _run_and_persist(lambda: _training_task(request, dataset)),
        )
    finally:
        session.close()
    return _job_response(job, f"{kind} training queued; poll /api/jobs/{job.job_id}")


def _submit_occupancy(background_tasks: BackgroundTasks, request: TrainRequest, kind: str):
    session = db_session()
    try:
        dataset = _dataset_or_404(session, request.dataset_id)
        job = jobs.submit(
            background_tasks,
            lambda: _run_and_persist(
                lambda: run_occupancy_experiment(
                    **_run_scope(dataset.dataset_id),
                    root=dataset.root_path,
                    dataset_id=dataset.dataset_id,
                    dataset_version=dataset.version,
                    building_id=request.building_id,
                    horizon_name=request.horizon,
                    random_seed=request.random_seed,
                    model_name=request.occupancy_model_name,
                    lookback_hours=request.lookback_hours,
                )
            ),
        )
    finally:
        session.close()
    return _job_response(job, f"{kind} queued; poll /api/jobs/{job.job_id}")


@app.post("/api/occupancy/train", response_model=JobResponse)
def train_occupancy(request: TrainRequest, background_tasks: BackgroundTasks) -> JobResponse:
    if request.feature_configuration.value.startswith(("A_", "B_", "C_")):
        raise HTTPException(
            status_code=422,
            detail="Occupancy training requires an occupancy-aware feature configuration",
        )
    if request.feature_configuration.value == "F_oracle_occupancy_diagnostic":
        raise HTTPException(status_code=422, detail="Oracle occupancy is an energy diagnostic only")
    return _submit_occupancy(background_tasks, request, "Occupancy")


@app.post("/api/occupancy/predict", response_model=JobResponse)
def predict_occupancy(request: ForecastRequest, background_tasks: BackgroundTasks) -> JobResponse:
    if request.occupancy_mode.value == "oracle":
        raise HTTPException(status_code=422, detail="Oracle occupancy is an energy diagnostic only")
    train_request = TrainRequest(
        dataset_id=request.dataset_id,
        building_id=request.building_id,
        model_name=request.model_name,
        horizon=request.horizon,
        lookback_hours=request.lookback_hours,
        feature_configuration=request.feature_configuration,
        occupancy_model_name=request.occupancy_model_name,
    )
    return _submit_occupancy(background_tasks, train_request, "Occupancy prediction")


@app.post("/api/energy/train", response_model=JobResponse)
def train_energy(request: TrainRequest, background_tasks: BackgroundTasks) -> JobResponse:
    _require_energy_measurement(request)
    if request.feature_configuration.value == "F_oracle_occupancy_diagnostic":
        raise HTTPException(
            status_code=422, detail="Oracle occupancy requires an explicit diagnostic request"
        )
    return _submit_training(background_tasks, request, "Energy")


@app.post("/api/energy/predict", response_model=JobResponse)
def predict_energy(request: ForecastRequest, background_tasks: BackgroundTasks) -> JobResponse:
    _require_energy_measurement(request)
    uses_oracle = (
        request.occupancy_mode.value == "oracle"
        or request.feature_configuration == FeatureConfiguration.ORACLE_OCCUPANCY
    )
    if uses_oracle and not request.diagnostic:
        raise HTTPException(status_code=422, detail="Oracle occupancy is diagnostic-only")
    train_request = TrainRequest(
        dataset_id=request.dataset_id,
        building_id=request.building_id,
        model_name=request.model_name,
        horizon=request.horizon,
        lookback_hours=request.lookback_hours,
        feature_configuration=(
            request.feature_configuration
            if request.occupancy_mode.value != "oracle"
            else FeatureConfiguration.ORACLE_OCCUPANCY
        ),
        occupancy_model_name=request.occupancy_model_name,
        energy_measurement=request.energy_measurement,
    )
    return _submit_training(background_tasks, train_request, "Model training and historical test evaluation (not a live forecast)")


@app.post("/api/experiments/run", response_model=JobResponse)
def run_experiment(request: ExperimentRunRequest, background_tasks: BackgroundTasks) -> JobResponse:
    _require_energy_measurement(request)
    _reject_oversized_run(request.model_name, request.horizon)
    session = db_session()
    try:
        dataset = _dataset_or_404(session, request.dataset_id)

        version_label = (
            dataset.version if request.dataset_version == "unknown" else request.dataset_version
        )

        def task() -> dict[str, Any]:
            if request.model_name.lower() in QUANTILE_MODELS:
                result = run_probabilistic_experiment(
                    **_run_scope(dataset.dataset_id),
                    root=dataset.root_path,
                    dataset_id=dataset.dataset_id,
                    dataset_version=version_label,
                    building_id=request.building_id,
                    horizon_name=request.horizon,
                    lookback_hours=request.lookback_hours,
                    feature_configuration=request.feature_configuration,
                    random_seed=request.random_seed,
                    energy_config=_energy_config(request),
                    occupancy_model_name=request.occupancy_model_name,
                )
            else:
                result = run_training_experiment(
                    **_run_scope(dataset.dataset_id),
                    root=dataset.root_path,
                    dataset_id=dataset.dataset_id,
                    dataset_version=version_label,
                    building_id=request.building_id,
                    model_name=request.model_name,
                    horizon_name=request.horizon,
                    lookback_hours=request.lookback_hours,
                    feature_configuration=request.feature_configuration,
                    random_seed=request.random_seed,
                    energy_config=_energy_config(request),
                    occupancy_model_name=request.occupancy_model_name,
                )
            # The JSON artifact remains the source of full metadata; the
            # relational row provides queryable experiment summaries.
            persist_result(result)
            return result

        job = jobs.submit(background_tasks, task)
    finally:
        session.close()
    return _job_response(job, f"Experiment queued; poll /api/jobs/{job.job_id}")


@app.post("/api/experiments/probabilistic", response_model=JobResponse)
def run_probabilistic(
    request: ExperimentRunRequest, background_tasks: BackgroundTasks
) -> JobResponse:
    _require_energy_measurement(request)
    request = request.model_copy(update={"model_name": "quantile_direct"})
    return run_experiment(request, background_tasks)


# Bulky details that no list view shows; the single-experiment endpoint returns them.
DETAIL_ONLY = {
    "measurement_metadata": {"source_provenance", "energy_conversion_summary"},
    "model_architecture": {"feature_columns", "normalization", "training_history"},
}


def _list_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    result = dict(metadata or {})
    for section, hidden in DETAIL_ONLY.items():
        if isinstance(result.get(section), dict):
            result[section] = {k: v for k, v in result[section].items() if k not in hidden}
    return result


def _model_usable(metadata: dict[str, Any] | None) -> bool:
    """A saved tree model opens only with the scikit-learn version that wrote it."""
    metadata = metadata or {}
    saved = (metadata.get("model_architecture") or {}).get("sklearn_version")
    path = metadata.get("checkpoint_path")
    return bool(saved == version("scikit-learn") and path and Path(path).exists())


@app.get("/api/experiments")
def list_experiments() -> list[dict[str, Any]]:
    session = db_session()
    try:
        return [
            {
                "experiment_id": row.experiment_id,
                "dataset_id": row.dataset_id,
                "model_name": row.model_name,
                "status": row.status,
                "building_id": row.building_id,
                "feature_configuration": row.feature_configuration,
                "metrics": row.metrics,
                "metadata": _list_metadata(row.metadata_json),
                "model_usable": _model_usable(row.metadata_json),
            }
            for row in list_experiment_rows(session)
        ]
    finally:
        session.close()


@app.get("/api/experiments/{experiment_id}")
def get_experiment(experiment_id: str) -> dict[str, Any]:
    session = db_session()
    try:
        row = session.get(ExperimentRow, experiment_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Experiment not found")
        return {
            "experiment_id": row.experiment_id,
            "dataset_id": row.dataset_id,
            "model_name": row.model_name,
            "status": row.status,
            "building_id": row.building_id,
            "feature_configuration": row.feature_configuration,
            "metrics": row.metrics,
            "metadata": row.metadata_json,
        }
    finally:
        session.close()


@app.get("/api/experiments/{experiment_id}/forecasts")
def get_forecasts(experiment_id: str) -> list[dict[str, Any]]:
    session = db_session()
    try:
        rows = (
            session.query(ForecastRow)
            .filter(ForecastRow.experiment_id == experiment_id)
            .order_by(ForecastRow.issue_timestamp, ForecastRow.horizon_step)
            .all()
        )
        return [
            {
                "experiment_id": row.experiment_id,
                "building_id": row.building_id,
                "issue_timestamp": row.issue_timestamp.isoformat(),
                "horizon_step": row.horizon_step,
                "p10": row.p10,
                "p50": row.p50,
                "p90": row.p90,
                "actual": row.actual,
                "calibrated_lower": row.calibrated_lower,
                "calibrated_upper": row.calibrated_upper,
            }
            for row in rows
        ]
    finally:
        session.close()


@app.post("/api/experiments/compare")
def compare_experiments(request: CompareRequest) -> dict[str, Any]:
    session = db_session()
    try:
        rows = [
            session.get(ExperimentRow, experiment_id) for experiment_id in request.experiment_ids
        ]
        missing = [
            experiment_id
            for experiment_id, row in zip(request.experiment_ids, rows, strict=True)
            if row is None
        ]
        if missing:
            raise HTTPException(status_code=404, detail=f"Experiments not found: {missing}")
        from campus_forecast.evaluation.comparison import require_compatible

        try:
            require_compatible(
                [{**row.metadata_json, "metadata": row.metadata_json} for row in rows]
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "experiments": [
                {
                    "experiment_id": row.experiment_id,
                    "model_name": row.model_name,
                    "metrics": row.metrics,
                }
                for row in rows
            ]
        }
    finally:
        session.close()


@app.post("/api/experiments/robustness", response_model=JobResponse)
def run_robustness(request: RobustnessRequest, background_tasks: BackgroundTasks) -> JobResponse:
    _require_energy_measurement(request)
    _reject_oversized_run(request.model_name, request.horizon)
    # The shared service is intentionally queued; the actual metric run uses
    # the same registered data path and corruption configuration as the CLI.
    session = db_session()
    try:
        dataset = _dataset_or_404(session, request.dataset_id)
        config = CorruptionConfig(
            seed=request.random_seed,
            occupancy_missing_percent=request.occupancy_missing_percent,
            weather_missing_percent=request.weather_missing_percent,
            outage_hours=request.outage_hours,
            occupancy_noise_std=request.occupancy_noise_std,
            outage_column_groups=("temperature_c", "humidity_pct")
            if request.corruption_mode == "weather"
            else (
                ("occupancy",)
                if request.corruption_mode == "occupancy"
                else ("occupancy", "temperature_c", "humidity_pct")
            ),
        )
        try:
            strategy = ImputationStrategy(request.imputation_strategy)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Unknown imputation strategy") from exc
        job = jobs.submit(
            background_tasks,
            lambda: _run_and_persist(
                lambda: run_robustness_experiment(
                    **_run_scope(dataset.dataset_id),
                    root=dataset.root_path,
                    dataset_id=dataset.dataset_id,
                    dataset_version=dataset.version,
                    building_id=request.building_id,
                    model_name=request.model_name,
                    horizon_name=request.horizon,
                    lookback_hours=request.lookback_hours,
                    feature_configuration=request.feature_configuration,
                    corruption=config,
                    imputation_strategy=strategy,
                    random_seed=request.random_seed,
                    energy_config=_energy_config(request),
                    occupancy_model_name=request.occupancy_model_name,
                )
            ),
        )
    finally:
        session.close()
    return _job_response(job, f"Robustness experiment queued; poll /api/jobs/{job.job_id}")


@app.post("/api/experiments/transfer", response_model=JobResponse)
def run_transfer(request: TransferRequest, background_tasks: BackgroundTasks) -> JobResponse:
    _require_energy_measurement(request)
    _reject_oversized_run(request.model_name, request.horizon)
    session = db_session()
    try:
        dataset = _dataset_or_404(session, request.dataset_id)

        def task() -> dict[str, Any]:
            if request.all_folds:
                from campus_forecast.services import run_leave_one_building_out_suite

                return run_leave_one_building_out_suite(
                    **_run_scope(dataset.dataset_id),
                    root=dataset.root_path,
                    dataset_id=dataset.dataset_id,
                    dataset_version=dataset.version,
                    model_name=request.model_name,
                    horizon_name=request.horizon,
                    lookback_hours=request.lookback_hours,
                    feature_configuration=request.feature_configuration,
                    adaptation_days=tuple(request.adaptation_days),
                    random_seed=request.random_seed,
                    energy_config=_energy_config(request),
                    occupancy_model_name=request.occupancy_model_name,
                    on_completed=persist_result,
                )
            return _run_and_persist(
                lambda: run_transfer_experiment(
                    **_run_scope(dataset.dataset_id),
                    root=dataset.root_path,
                    dataset_id=dataset.dataset_id,
                    dataset_version=dataset.version,
                    target_building=request.target_building,
                    model_name=request.model_name,
                    horizon_name=request.horizon,
                    lookback_hours=request.lookback_hours,
                    feature_configuration=request.feature_configuration,
                    adaptation_days=tuple(request.adaptation_days),
                    random_seed=request.random_seed,
                    energy_config=_energy_config(request),
                    occupancy_model_name=request.occupancy_model_name,
                )
            )

        job = jobs.submit(background_tasks, task)
    finally:
        session.close()
    return _job_response(job, f"Transfer experiment queued; poll /api/jobs/{job.job_id}")


@app.get("/api/explanations/{experiment_id}")
def get_explanation(experiment_id: str, horizon_step: int = 1) -> dict[str, Any]:
    from campus_forecast.evaluation.explainability import explain_checkpoint

    experiment = get_experiment(experiment_id)
    metadata = experiment.get("metadata") or {}
    value = metadata.get("checkpoint_path")
    if not value:
        return {
            "experiment_id": experiment_id,
            "feature_importance": [],
            "shap": [],
            "note": "No saved fitted checkpoint",
        }
    checkpoint = Path(value).resolve()
    if not checkpoint.is_relative_to(settings.checkpoints_dir.resolve()):
        raise HTTPException(status_code=400, detail="Unsafe checkpoint path")
    if checkpoint.suffix == ".pt":
        return {
            "experiment_id": experiment_id,
            "feature_importance": [],
            "shap": [],
            "note": "Tree impurity importance and tree SHAP are unsupported for LSTM/GRU checkpoints. Sequence attribution has not been implemented.",
        }
    try:
        import joblib

        result = explain_checkpoint(joblib.load(checkpoint), horizon_step=horizon_step)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Explanation unavailable: {exc}") from exc
    result["experiment_id"] = experiment_id
    json_dump(result, settings.reports_dir / f"{experiment_id}-explanation-h{horizon_step}.json")
    return result


@app.post("/api/scenarios")
def run_scenario(request: ScenarioRunRequest) -> dict[str, Any]:
    experiment = get_experiment(request.experiment_id)
    checkpoint_value = (experiment.get("metadata") or {}).get("checkpoint_path")
    if not checkpoint_value:
        raise HTTPException(
            status_code=422,
            detail="This experiment has no saved model checkpoint for scenario analysis",
        )
    checkpoint = Path(str(checkpoint_value)).resolve()
    try:
        checkpoint.relative_to(settings.checkpoints_dir.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Unsafe checkpoint path") from exc
    if not checkpoint.exists():
        raise HTTPException(status_code=404, detail="Saved model checkpoint not found")
    try:
        import joblib

        payload = joblib.load(checkpoint)
    except Exception as exc:
        raise HTTPException(
            status_code=422, detail=f"Could not load model checkpoint: {exc}"
        ) from exc
    reference = payload.get("explanation_features", payload.get("reference_features"))
    model = payload.get("model")
    if reference is None or model is None:
        raise HTTPException(status_code=422, detail="Checkpoint has no scenario reference features")
    try:
        return scenario_prediction(
            model,
            reference,
            DomainScenarioRequest(
                occupancy_multiplier=request.occupancy_multiplier,
                temperature_delta_c=request.temperature_delta_c,
                humidity_delta_pct=request.humidity_delta_pct,
                working_day_override=request.working_day_override,
            ),
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/reports/generate")
def generate_report(request: ReportRequest) -> dict[str, str]:
    experiment = get_experiment(request.experiment_id)
    metadata = experiment.get("metadata", {})
    if metadata.get("data_is_demo", False):
        raise HTTPException(
            status_code=422, detail="DEMO DATA cannot be included in a research report"
        )
    if (
        not metadata.get("measurement_metadata", {})
        .get("source_provenance", {})
        .get("verified_official_i_blend")
    ):
        raise HTTPException(
            status_code=422,
            detail="Research reports require source files verified against the official I-BLEND manifest",
        )
    output = settings.reports_dir / f"{request.experiment_id}.html"
    path = generate_html_report({**metadata, "metrics": experiment.get("metrics", {})}, output)
    return {"experiment_id": request.experiment_id, "path": str(path)}


@app.get("/api/study")
def study_results() -> dict[str, Any]:
    """Saved two-stage study results. A stage that has not run is null, never estimated."""

    def read(name: str) -> Any:
        path = settings.study_evidence_root / f"{name}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    return {
        "selection": read("selection"),
        "validation": read("validation-summary"),
        "test": read("test-summary"),
        "transfer": _study_transfer(settings.study_evidence_root),
    }


def _study_transfer(folder: Path) -> list[dict[str, Any]] | None:
    """Unseen-building test errors, relative to each building's better simple rule."""
    paths = [folder / "transfer-test-scores.csv", folder / "test-scores.csv"]
    if not all(path.exists() for path in paths):
        return None
    transfer, scores = (pd.read_csv(path) for path in paths)
    rules = scores[scores["model"].isin(["persistence", "seasonal_naive"])]
    best = rules.groupby(["building", "horizon"])["mae"].min().rename("rule_mae")
    transfer = transfer.join(best, on=["building", "horizon"])
    transfer["mae_ratio"] = transfer["mae"] / transfer["rule_mae"]
    transfer["occupancy"] = transfer["features"] != "C"
    columns = ["building", "horizon", "days", "setting", "occupancy", "mae_ratio"]
    return transfer[columns].to_dict("records")


@app.get("/api/reports/{experiment_id}.html")
def download_report(experiment_id: str) -> FileResponse:
    path = (settings.reports_dir / f"{experiment_id}.html").resolve()
    try:
        path.relative_to(settings.reports_dir.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Unsafe report path") from exc
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report has not been generated")
    return FileResponse(
        path, media_type="text/html", filename=path.name, content_disposition_type="inline"
    )


def run() -> None:
    import uvicorn

    uvicorn.run("campus_forecast.api.main:app", host="127.0.0.1", port=8000, reload=False)
