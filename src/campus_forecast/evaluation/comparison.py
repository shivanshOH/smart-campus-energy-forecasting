"""Reject scientifically incompatible experiment comparisons."""

from __future__ import annotations

import json


def comparison_key(record: dict) -> tuple:
    metadata = record.get("metadata") or record
    return (
        record.get("dataset_id"),
        metadata.get("dataset_version"),
        record.get("building_id"),
        metadata.get("target_unit"),
        metadata.get("forecast_horizon_steps"),
        json.dumps(metadata.get("test_period", {}), sort_keys=True),
        record.get("feature_configuration"),
        json.dumps(
            metadata.get("measurement_metadata", {}).get("energy_measurement_config", {}),
            sort_keys=True,
        ),
        metadata.get("model_architecture", {}).get("evaluation_sample_hash"),
    )


def require_compatible(records: list[dict]) -> None:
    if not records:
        raise ValueError("Select experiments to compare")
    if any(comparison_key(row) != comparison_key(records[0]) for row in records[1:]):
        raise ValueError(
            "Experiments must share dataset/version, building, unit, horizon, evaluation period/sample, features and measurement configuration"
        )
