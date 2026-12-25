"""Report generation that refuses to label demo results as research results."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from campus_forecast.exceptions import DataUnavailableError


def _number(value: Any) -> str:
    return f"{value:,.4f}" if isinstance(value, float) else str(value)


def _period(value: Any) -> str:
    value = value or {}
    return f"{value.get('start', 'start not recorded')} to {value.get('end', 'end not recorded')}"


def _configuration_rows(record: dict[str, Any]) -> str:
    steps = record.get("forecast_horizon_steps")
    rows = {
        "Experiment": record.get("experiment_id"),
        "Building": record.get("building_id"),
        "Inputs": record.get("feature_configuration"),
        "Forecast length": f"{steps * 10} minutes" if steps else None,
        "Past readings used": record.get("input_window_steps"),
        "Training period": _period(record.get("train_period")),
        "Validation period": _period(record.get("validation_period")),
        "Test period": _period(record.get("test_period")),
        "Unit": record.get("target_unit"),
        "Random seed": record.get("random_seed"),
        "Data version": record.get("dataset_version"),
        "Saved": record.get("created_at"),
    }
    return "".join(
        f"<tr><th>{html.escape(key)}</th><td>{html.escape(str(value))}</td></tr>"
        for key, value in rows.items()
        if value is not None
    )


def generate_html_report(record: dict[str, Any], output_path: str | Path) -> Path:
    if record.get("data_is_demo", False):
        raise DataUnavailableError(
            "Synthetic DEMO DATA cannot be included in a research-performance report"
        )
    if (
        not record.get("measurement_metadata", {})
        .get("source_provenance", {})
        .get("verified_official_i_blend")
    ):
        raise DataUnavailableError(
            "Research reporting requires source files verified against the official I-BLEND acquisition manifest; unverified local/fixture data is excluded"
        )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    title = html.escape(str(record.get("model_name", "Campus energy experiment")))
    metrics = record.get("metrics", {})
    provenance = record.get("measurement_metadata", {}).get("source_provenance", {})
    source_label = (
        "I-BLEND with user-authorized NOAA airport weather"
        if provenance.get("supplemental_weather")
        else "Original I-BLEND release"
    )
    source_note = (
        "NOAA relative humidity is derived from observed temperature and dewpoint. Airport weather and assumed observation-time availability are documented extensions."
        if provenance.get("supplemental_weather")
        else "Source identity is verified against the official acquisition manifest."
    )
    metric_rows = "".join(
        f"<tr><td>{html.escape(str(key))}</td><td>{html.escape(_number(value))}</td></tr>"
        for key, value in sorted(metrics.items())
    )
    body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:system-ui;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#172033}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #d6dbe5;padding:.5rem;text-align:left}}
pre{{overflow:auto;font-size:.75rem}}
.note{{background:#f2f6fb;padding:1rem;border-left:4px solid #2b6cb0}}</style></head>
<body><h1>{title}</h1>
<p>{html.escape(source_label)}. {html.escape(source_note)}</p>
<p class="note">This report contains persisted experiment metadata and measured model outputs. Prediction intervals are empirical calibrated intervals, not guarantees. What-if scenarios are model-based and non-causal.</p>
<h2>Experiment configuration</h2><table><tbody>{_configuration_rows(record)}</tbody></table>
<h2>Metrics</h2><table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>{metric_rows}</tbody></table>
<details><summary>Full saved record</summary><pre>{html.escape(json.dumps(record, indent=2, default=str))}</pre></details>
<h2>Limitations</h2><ul><li>Results are valid only for the supplied dataset coverage and split.</li>
<li>Future observed occupancy and weather are excluded from operational configurations.</li>
<li>Exact DECODE reproduction is not claimed where the paper leaves implementation details unspecified.</li></ul>
</body></html>"""
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(body, encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
