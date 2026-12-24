# Environment restoration and backend validation

> **Historical report.** Some statuses below are out of date, including items marked blocked. See [current status](CURRENT_STATUS.md).

## Environment and commands

Windows CPython 3.12.10 meets the declared Python >=3.11 requirement. `pyproject.toml` declares the project, Hatchling >=1.25, and the dev and research extras. `requirements.txt` is an editable wrapper for the dev extra. No Python lock file was present. The existing audit reports and worktree edits were retained. A fresh `E:\major\.venv` was created.

| Command from the repository root | Exit and result |
|---|---|
| `python -m venv .venv` | 0. Created an isolated interpreter. |
| `.venv/Scripts/python.exe -m pip --retries 0 --timeout 8 install -e '.[dev,research]'` | 1. Hatchling build isolation failed with `[Errno 11001] getaddrinfo failed` for the package index, then reported no matching Hatchling version. A direct Windows DNS query returned Access is denied. |
| `.venv/Scripts/python.exe -m pip --isolated install --no-index --find-links .venv/preflight/wheelhouse -e '.[dev,research]'` | 1. No available Hatchling wheel meeting >=1.25 in the recovered cache. |
| `.venv/Scripts/python.exe -m pip --isolated install --no-index --find-links .venv/preflight/wheelhouse 'pandas>=2.1,<3' 'numpy>=1.26,<3'` | 0. Resolved pandas 2.2.3 and NumPy 2.5.5 from compatible cached distributions. |
| `.venv/Scripts/python.exe -m pip --isolated install --no-index --find-links .venv/preflight/wheelhouse 'torch>=2.2,<3'` | 0. Resolved PyTorch 2.15.0. |
| `.venv/Scripts/python.exe -m pytest -q` | 1. No module named pytest. Zero tests collected. |
| `.venv/Scripts/python.exe -m ruff check .` | 1. No module named ruff. |
| `.venv/Scripts/python.exe -m compileall -q src tests` | 0. Python syntax compiled. |
| `.venv/Scripts/python.exe -c "from campus_forecast.api.main import app; print(app.title)"` | 1. No module named fastapi. API health, forecast, submission/retrieval and SQLAlchemy migration tests remain blocked. |

The shell's default pip cache was empty. The host's existing pip HTTP cache contained reusable wheel payloads, and the audit inspected the bundled runtime cache. The isolated wheelhouse was reconstructed from original cache bytes and pip resolved the declared bounds offline. The full install remains incomplete. No package constraints were changed. Resolved versions are in `.venv/preflight/validation/versions.txt`; original command output is in `pip-install.log`, `pip-offline.log`, and the partial installation logs under `.venv/preflight`.

## Dataset path and protocol checks

The first plan-only invocation failed because the NOAA manifest pointed to the original computer's absolute path. The updated loader resolves the standard local NOAA sibling directory, and source provenance verifies current bytes against the acquisition manifest while retaining the acquisition identity. The retry passed and retained dataset fingerprint `4b9a1a29f0c21ef6`. The retry's saved plan is `.venv/preflight/plan/reports/research-execution-plan.json`.

## Persistence and modification log

- `api/main.py` and `storage.py` put the experiment and preview in one SQL transaction. `tests/test_service_api.py` adds a regression for a malformed preview. The full FastAPI/SQLAlchemy test is blocked. Failed DB writes can still leave independently written model files; the relational result and preview now share a commit.
- `reporting.py` publishes HTML through a sibling temporary file and atomic replacement. API report generation reads an existing experiment and performs no database writes. Active duplicate jobs are still possible because the in-process store assigns independent IDs. No authenticated endpoint, migration, application crash/retry or duplicate-submission integration test passed on this host.
- `data/loader.py` and `data/provenance.py` support relocation without rewriting raw manifests or changing the historical pilot identity.
- `research.py` pins the approved 90-day timestamps and includes them in new suite/resume identities. Plan-only defers checkpoints and API imports and produced no full matrix.
- `scripts/bounded_research_preflight.py` runs fixed small cohorts with separate outputs, measured cases and matched prediction keys. The checklist and readiness, hardware, protocol and dataset reports were updated; the prior frozen inventory continues to document the same workload counts.
- The new pytest initialization creates its own isolated temporary database, data directory and artifact root before API collection. During the preflight API commands were configured with `CAMPUS_ARTIFACT_ROOT=E:/major/.venv/preflight/validation` and `CAMPUS_DATABASE_URL=sqlite:///E:/major/.venv/preflight/validation/validation.db`. Experiment/checkpoint artifacts were written only under `.venv/preflight`.

## Component validation results

- Isolated plan-only retry exited 0. Checks also passed for all seven building energy grids and the four approved horizon masks, the 303-key C/E/F feature cohort, and comparative seasonal occupancy forecasts at four horizons.
- All five saved historical PyTorch LSTM checkpoints loaded through the actual checkpoint loader and produced finite one-step Wh values on an inference probe. The check used synthetic probe inputs for checkpoint execution only. Saved checkpoint hashes were unchanged. The restored PyTorch build is CPU-only.
- The read-only production SQLite backup made a separate fixture containing 1 dataset, 23 experiments and 864 forecast rows. The copied DB passed SQLite integrity checking; the production file SHA-256 was unchanged. Application migration and transaction rollback remain blocked by missing SQLAlchemy/FastAPI.
- An injected report replace failure preserved the prior valid output and left no temporary file. The retry wrote valid HTML. The first component harness attempt correctly failed because its synthetic request omitted verified source provenance; the fixed fixture explicitly supplied that test flag.

Detailed component checks and logs are in .venv/preflight/validation/component-checks.json and components-retry.log.
