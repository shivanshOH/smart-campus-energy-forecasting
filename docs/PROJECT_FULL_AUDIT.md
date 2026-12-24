# Campus energy forecasting workspace audit

> **Historical report.** Some statuses below are out of date, including items marked blocked. See [current status](CURRENT_STATUS.md).

**22 December 2026. Full research execution is blocked at preflight.** Audited `E:\major`, including the active dirty working tree, local sources, documentation, saved real-data results, model artifacts and SQLite. No matrix job ran. Existing edits, raw files, experiment records and the live database were preserved.

## Module and application flow

| Entry point | Dependencies and output |
|---|---|
| `cli.py`, `data/download.py`, `data/weather.py` | Acquisition, provenance manifests and data-audit dispatch. Official release archives, extracted observations and alternate NOAA data are separate. |
| `data/loader.py`, `audit.py`, `units.py`, `coverage.py`, `provenance.py`, `external.py` | Discover and classify sources; normalize time and building IDs; align modalities; integrate and audit measurement completeness. External data loaders are distinct from the I-BLEND execution path. |
| `pipeline/preprocessing.py`, `features.py`, `windows.py`, `splits.py` | Causal handling and training-only scalers; lagged history, calendar and forecast/oracle occupancy; direct target construction and partition masks. |
| `models/baselines.py`, `energy.py`, `occupancy.py`, `probabilistic.py` | Lag rules, sklearn tabular models, optional PyTorch sequence models, seasonal and tree occupancy, per-step quantiles and conformal calibration. |
| `services.py`, `research.py`, `evaluation/*` | Individual experiment services plus orchestration, matched comparisons, metrics and block statistics, transfer, robustness and explanation. `reporting.py` produces HTML; `storage.py` handles SQL rows and previews. |
| `api/main.py`, `api/schemas.py`, `api/jobs.py`, `config.py` | FastAPI path/request checks, process-memory jobs, experiments and predictions, explanations, scenarios and HTML routes. Docker and environment examples show default ports/storage. |
| `frontend/src/main.tsx`, `App.tsx`, `api.ts`, `styles.css` | Dashboard routes/panels, React API fetches and job polling, dataset and building panels, experiment history, charts, robustness, transfer and scenarios. Vite proxy and Nginx config are separate entry points. |
| `tests/`, `frontend/src/App.test.tsx`, manifests and docs | Python unit, fixture and API coverage; frontend mocks; build/dependency settings; design, status and reproducibility history. |

## Verified evidence

- Source inventory, SHA-256 and ZIP extraction checks passed. See `DATASET_QUALITY_REPORT.md` for denominators and alignment and `dataset_coverage.csv` for per-file diagnostics.
- On-disk SQLite `integrity_check` returned `ok`; `foreign_key_check` returned no rows. Opened with `mode=ro`, and the main file SHA-256 was identical before and after inspection. Tables contain 1 dataset, 0 building-metadata rows, 23 experiments and 864 preview rows. All 23 DB experiment IDs match JSON records. Both calibrated interval columns are present and user_version is zero. API derives buildings from audited coverage when dedicated rows are unavailable.
- Independently inner-joined the accepted pilot CSVs by building, issue timestamp, target timestamp and horizon step. All 303 matched labels agreed. Academic Building, seed 17, 1–14 September 2016, target days 12–14 September. MAE in Wh was 268.632 for A (2a0ded06aaf6ae5a), 301.489 for E (20e872b86efde38e), and 300.714 for F (d7647a667a9b75c4). E was 32.857 Wh worse than A. C is absent from this matched Random Forest comparison, so the result cannot isolate occupancy. Three target dates are insufficient for an inferential improvement claim.
- Accepted pilot manifest records nine completed cases, including real LSTM, occupancy, quantile and weather-missingness cases. Stored P50 MAE is 266.020 Wh with empirical interval coverage 79.54% over 303 pairs for the A quantile pilot. The clean/corrupted weather pilot case shows a small descriptive difference, and is a missingness case.
- Current Vitest ran 7 tests successfully. Current TypeScript and Vite production build passed with a 647.28 kB main bundle and advisory. Installed frontend tools were called via Node because npm.cmd is unavailable in the shell. The build used existing locked dependency files.

## Implemented paths requiring current runtime verification

The source contains chronological training and inverse-scaled point metrics, separate occupancy modes, quantile calibration, a seven-fold runner, robustness and checkpoint-based scenarios. This host lacks several Python dependencies, so historical validations are listed separately in `artifacts/reports/final-software-validation.json`. No current API startup, migration fixture, live dashboard integration or deserialization of saved checkpoints is claimed. Production SQLite was deliberately inspected without importing the API. The dashboard test suite uses API mocks, and responsive layout exists in CSS but was not verified with a live backend and viewport sweep.

## Software and persistence findings

- At module import the API initializes SQLite, creates tables and may issue additive ALTER TABLE statements. There is no formal versioned migration history. Experiment metadata and forecast previews commit separately. A preview error can leave a partially persisted experiment.
- Job IDs are random and process-local. Result rows use deterministic identities and upserts; identical active submissions can still repeat training. SQL upsert and preview write sequencing deserves parallel request and crash/retry testing.
- Energy prediction normally launches a service fit and stores predictions. The scenario and explanation routes load fitted tabular checkpoints. A dashboard option for DECODE-style LSTM needs PyTorch at runtime. The explains dropdown can list unsupported checkpoint families; the API has explicit family limitations. The energy predict route does not pass its requested issue timestamp to training, and the development sample flag is declared but unused. The operational prediction route now requires the diagnostic flag for either form of an oracle request.
- Configured seeds, data and protocols differ between the dashboard and batch. Source identity is based in part on absolute paths, which affects portability. Postprocessing now selects experiment IDs from the active manifest, including its completed transfer folds. A statistics-only group needs a manifest containing evaluated runs.
- The default research matrix still executes aliases and refits identical clean robustness models. `FROZEN_EXPERIMENT_INVENTORY.json` counts both runner slots and canonical workloads. The estimate excludes downstream report/explanation costs and learning attempts that depend on observed availability.

## Remaining for scientific acceptance

Freeze dates, primary occupancy estimator and weather-noise policy, reproduce the isolated API and checkpoint tests, then benchmark bounded 24-hour RF/LOBO tasks. Complete the primary C/E/F ablation, both transfer variants, probabilistic and robustness studies, and the final limitations and privacy analysis using real scored outputs. See `PROJECT_MASTER_CHECKLIST.md` for dependencies and acceptance criteria.

