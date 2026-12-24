# Reproducibility workflow



## Environment



Record the Python version, package install command, operating system, CPU/GPU availability and random seed in experiment metadata. The default implementation is CPU compatible. PyTorch, LightGBM and SHAP are optional extras.



Supported development versions are Python 3.11–3.13 and Node.js 20.19 or newer. Install the frontend with `npm ci`; the committed `frontend/package-lock.json` is the reproducibility lockfile.



## Real-data workflow



1. Run `python -m campus_forecast.cli download` and retain the manifest and SHA-256 hashes.

2. Inspect columns; audit with explicit W, instantaneous-power, Wh and one-minute semantics.

3. Check the seven buildings and each modality's measured coverage.

4. Run `python -m campus_forecast.research --pilot`, then prepare the larger-machine protocol with `python -m campus_forecast.research --analysis-days 90 --plan-only`.

5. Retain the suite manifest, predictions, checkpoints and generated reports.

6. The research runner requires official-manifest provenance and a seven-building audit.



## Demo-data boundary



`campus-demo` creates a synthetic software fixture for smoke testing. It is marked `DEMO DATA`, written to a separate report path, and rejected by research-report generation. It is not a benchmark and must not be cited as I-BLEND performance.



## Leakage checks



- Source timestamps are sorted and aligned before windowing.

- Window targets are strictly after the issue timestamp.

- Train-only causal imputers and scalers are fit before validation/test transformation.

- Future occupancy enters an operational energy configuration only through `occupancy_pred`.

- Future observed weather never enters an issue table; only historical weather values are used.

- Oracle occupancy is a separate diagnostic configuration and requires an explicit diagnostic flag at the API boundary.

- Few-shot adaptation rows are separated from subsequent evaluation rows.



## Project status matrix



| Component | Implemented | Unit tested | Integration tested | Fixture tested | Actual I-BLEND evaluated |

| --- | --- | --- | --- | --- | --- |

| Figshare acquisition, integrity, extraction | Yes | Yes | Official downloads succeeded | Yes | All four original archives |

| NOAA weather extension | Yes | QC, units and duplicate tests | Five annual files and source manifests | Yes | 2013–2017 airport observations |

| Units and energy completeness | Yes | Elapsed-time and coverage tests | Loader and services | Yes | All seven source grids and threshold counts |

| DECODE-style normalization/checkpoints | Yes | Train-only leakage and load tests | Training and persistence | Yes | Energy-only and historical-occupancy pilot LSTMs |

| Predicted and oracle occupancy integration | Yes | Expanding-window mutation and observed-label tests | Training services | Yes | Pilot A/E/F comparison on 303 common targets |

| Seven-building transfer | Yes | Chronology utilities | Single-fold service fixtures | Yes | Full seven-fold study pending larger computer |

| Probabilistic calibration | Yes | Validation-only calibration tests | API and live dashboard | Yes | Ten-minute pilot, other horizons pending |

| Robustness exposure | Yes | Corruption and outage tests | Matched test service | Yes | One 5% weather case, seed 17 |

| Explainability and scenario workflow | Yes | Model reload and unsupported-feature checks | API and live browser | Yes | Pilot forest SHAP, permutation, grouped scores and calendar scenario |

| Dashboard and persisted reports | Yes | Seven frontend interactions | Live backend/browser | Mock fixtures plus real records | Pilot predictions and HTML reports |

| Dependent-sample statistics | Yes | Grouping and block tests | Persisted pilot summaries | Yes | Short pilot only, no significance claim |



## Source and runtime evidence from 8 December 2026



The official Figshare archives and the separately authorized NOAA annual files are present locally with verified acquisition manifests. Run `python -m campus_forecast.cli download`, followed by `python -m campus_forecast.data.weather`, to acquire the same source products. Run `python -m campus_forecast.research --pilot` before the full matrix. The extension uses airport observations and derived relative humidity and is declared in every experiment through source provenance.



The recorded pilot uses a 14-day period, seed 17, one building and a ten-minute horizon. Predictions, normalization metadata, genuine model checkpoints, database rows and reports are persisted. Inspect `artifacts/reports/research-pilot-results.json` for sample counts and measured durations. This pilot provides limited independent days and cannot establish robust performance improvements across buildings or seeds.



Validation includes Python unit/service/API/leakage checks, linting, a clean npm install, frontend interactions and a production build. The live browser check verified backend connectivity, persisted P10/P50/P90 and calibrated intervals, horizon-specific SHAP/permutation output, a calendar scenario and HTML report generation. The frontend build reports a bundle-size advisory. Windows joblib can warn when physical-core detection is unavailable and use logical cores.



The observed machine has 20 logical CPUs and approximately 15.6 GiB physical memory. Available disk was approximately 139 GiB at measurement time. Full multi-horizon pooled training can require substantially more memory and storage than the small pilot. Full-matrix runtimes and hardware sufficiency must be measured before asserting complete evaluation. The three planned seeds and all four horizons remain separate acceptance items.



The completed pilot uses 1–14 September 2016 and has nine completed tasks with no blocked tasks or software failures. The user approved a shared 90-day full-study cohort and chose to retain the current unrestricted models for a larger computer. The complete seven-building, four-horizon, three-seed matrix remains pending that execution environment. The prepared protocol records its actual selected dates and retains existing model settings.


## Larger-computer execution protocol

The user approved a shared 90-day study and retained the existing unrestricted models. The availability-selected period is 25 July–22 October 2017. Prepare its manifest with `python -m campus_forecast.research --analysis-days 90 --plan-only`. On the execution machine, acquire the verified sources, complete its pilot, then run `python -m campus_forecast.research --analysis-days 90`. The full matrix has not been executed locally.

Explicit study periods retain identical split boundaries across feature configurations. One-day few-shot budgets constrain labelled target timestamps and permit earlier historical input context. All adaptation labels and source fitting targets remain before target evaluation. The transfer baseline uses energy-only features.

The recorded final validation has 57 passing Python tests and seven passing frontend interactions. Ruff, npm clean installation and the production build pass. Detailed evidence is saved in `artifacts/reports/final-software-validation.json`.
