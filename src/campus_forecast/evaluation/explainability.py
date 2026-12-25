"""Feature attribution and explicitly non-causal scenario analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from campus_forecast.exceptions import OptionalDependencyError


def tree_feature_importance(model: object, feature_names: list[str]) -> pd.DataFrame:
    values = getattr(model, "feature_importances_", None)
    if values is None:
        raise ValueError("Model does not expose tree feature_importances_")
    values = np.asarray(values, dtype=float)
    if len(values) != len(feature_names):
        raise ValueError("feature_names length does not match model importance length")
    result = pd.DataFrame({"feature": feature_names, "importance": values})
    return result.sort_values("importance", ascending=False).reset_index(drop=True)


def permutation_feature_importance(
    model: object,
    features: object,
    targets: object,
    feature_names: list[str],
    *,
    scoring: str = "neg_mean_absolute_error",
    random_state: int = 42,
    n_repeats: int = 5,
) -> pd.DataFrame:
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        model,
        np.asarray(features),
        np.asarray(targets),
        scoring=scoring,
        random_state=random_state,
        n_repeats=n_repeats,
    )
    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def shap_feature_importance(
    model: object, features: object, feature_names: list[str]
) -> pd.DataFrame:
    try:
        import shap
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise OptionalDependencyError("SHAP is required for SHAP explanations") from exc
    explainer = shap.TreeExplainer(model)
    values = explainer(np.asarray(features)).values
    values = np.asarray(values)
    if values.ndim > 2:
        values = values.reshape(values.shape[0], -1, values.shape[-1]).mean(axis=1)
    importance = np.abs(values).mean(axis=0)
    return (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": importance})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def explain_checkpoint(payload: dict, *, horizon_step: int = 1, seed: int = 42) -> dict:
    """Explain a persisted tabular model on a bounded held-out sample.

    Permutations are diagnostic sensitivity scores, not causal contributions.
    SHAP and permutation magnitudes are returned in original target units.
    """
    wrapped = payload["model"]
    model = getattr(wrapped, "model", wrapped)
    estimators = getattr(model, "estimators", None)
    if not estimators or not 1 <= horizon_step <= len(estimators):
        raise ValueError("No fitted direct estimator for the requested horizon")
    h = horizon_step - 1
    estimator = estimators[h]
    raw = payload["explanation_features"].copy()
    targets = payload["explanation_targets"].to_numpy()[:, h]
    names = list(raw.columns)
    result = {
        "horizon_step": horizon_step,
        "sample_rows": len(raw),
        "feature_importance": [],
        "permutation": [],
        "shap": [],
        "groups": [],
        "limitations": [],
    }
    scaled = wrapped.feature_scaler.transform(raw) if hasattr(wrapped, "feature_scaler") else raw
    target_span = 1.0
    if hasattr(wrapped, "target_scaler"):
        state = wrapped.target_scaler.state_dict()
        column = wrapped.target_columns[h]
        target_span = state["maximum"][column] - state["minimum"][column]
    try:
        result["feature_importance"] = tree_feature_importance(estimator, names).to_dict(
            orient="records"
        )
    except ValueError:
        result["limitations"].append("This is not a tree model, so split-based importance is unavailable")
    try:
        attribution = shap_feature_importance(estimator, scaled, names)
        attribution["mean_abs_shap"] *= target_span
        result["shap"] = attribution.to_dict(orient="records")
    except Exception as exc:
        reason = (
            "it supports tree models only"
            if not result["feature_importance"]
            else f"{type(exc).__name__}: {exc}"
        )
        result["limitations"].append(f"SHAP unavailable: {reason}")
    prediction = wrapped.predict(raw)[:, h]
    clean_error = float(np.mean(np.abs(targets - prediction)))
    rng = np.random.default_rng(seed)
    ranked = [row["feature"] for row in result["feature_importance"]] or names
    for name in ranked[:20]:
        scores = []
        for _ in range(3):
            modified = raw.copy()
            modified[name] = rng.permutation(modified[name].to_numpy())
            scores.append(
                float(np.mean(np.abs(targets - wrapped.predict(modified)[:, h]))) - clean_error
            )
        result["permutation"].append(
            {
                "feature": name,
                "importance_mean": float(np.mean(scores)),
                "importance_std": float(np.std(scores)),
            }
        )
    groups = {
        "occupancy": [n for n in names if "occupancy" in n],
        "weather": [n for n in names if "temperature" in n or "humidity" in n],
        "historical_energy": [
            n for n in names if n.startswith(("energy_wh_lag_", "energy_kwh_lag_"))
        ],
        "calendar": [
            n
            for n in names
            if any(t in n for t in ("hour_", "dow_", "month_", "working_day", "high_activity"))
        ],
    }
    for group, columns in groups.items():
        if not columns:
            continue
        modified = raw.copy()
        order = rng.permutation(len(raw))
        modified[columns] = raw[columns].to_numpy()[order]
        score = float(np.mean(np.abs(targets - wrapped.predict(modified)[:, h]))) - clean_error
        result["groups"].append(
            {
                "group": group,
                "permutation_mae_increase": score,
                "feature_count": len(columns),
                "mean_abs_shap_sum": sum(
                    row["mean_abs_shap"] for row in result["shap"] if row["feature"] in columns
                )
                if result["shap"]
                else None,
            }
        )
    result["note"] = (
        "Held-out sample attribution; per-feature permutation limited to the top 20 impurity-ranked features, three repeats. Correlated lags affect interpretation. Non-causal."
    )
    return result


@dataclass(frozen=True)
class ScenarioRequest:
    occupancy_multiplier: float = 1.0
    temperature_delta_c: float = 0.0
    humidity_delta_pct: float = 0.0
    working_day_override: float | None = None


def apply_scenario(features: pd.DataFrame, scenario: ScenarioRequest) -> pd.DataFrame:
    """Modify feature columns for a model-based what-if scenario."""

    if scenario.occupancy_multiplier < 0:
        raise ValueError("occupancy_multiplier must be non-negative")
    output = features.copy()
    occupancy_columns = [column for column in output if "occupancy" in str(column).lower()]
    temperature_columns = [column for column in output if "temperature" in str(column).lower()]
    humidity_columns = [column for column in output if "humidity" in str(column).lower()]
    for changed, columns, name in (
        (scenario.occupancy_multiplier != 1, occupancy_columns, "occupancy"),
        (scenario.temperature_delta_c != 0, temperature_columns, "temperature"),
        (scenario.humidity_delta_pct != 0, humidity_columns, "humidity"),
    ):
        if changed and not columns:
            raise ValueError(f"Selected model has no {name} input to modify")
    output[occupancy_columns] = output[occupancy_columns] * scenario.occupancy_multiplier
    output[temperature_columns] = output[temperature_columns] + scenario.temperature_delta_c
    output[humidity_columns] = output[humidity_columns] + scenario.humidity_delta_pct
    if scenario.working_day_override is not None:
        calendar_columns = [column for column in output if "working_day" in str(column)]
        if not calendar_columns:
            raise ValueError("Selected model has no working-day input to modify")
        output[calendar_columns] = scenario.working_day_override
    return output


def scenario_prediction(
    model: object,
    features: pd.DataFrame,
    scenario: ScenarioRequest,
) -> dict[str, object]:
    baseline = np.asarray(model.predict(features), dtype=float)
    modified_features = apply_scenario(features, scenario)
    scenario_values = np.asarray(model.predict(modified_features), dtype=float)
    return {
        "label": "model_based_what_if",
        "interpretation": "Not a causal estimate and not a guarantee of energy savings.",
        "baseline": baseline.tolist(),
        "scenario": scenario_values.tolist(),
        "difference": (scenario_values - baseline).tolist(),
        "sample_rows": len(features),
        "mean_baseline": baseline.mean(axis=0).tolist(),
        "mean_scenario": scenario_values.mean(axis=0).tolist(),
        "request": scenario.__dict__,
    }
