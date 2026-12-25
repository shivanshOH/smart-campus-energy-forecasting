# Campus Energy Forecasting



Privacy-aware, occupancy-aware probabilistic multi-horizon energy forecasting with cross-building generalization.



This repository implements a research platform built around the DECODE methodology and extends it with:



- forecasted-occupancy integration rather than operational use of future occupancy observations;

- direct 10-minute, 1-hour, 6-hour and 24-hour multi-horizon evaluation;

- chronological and leave-one-building-out evaluation;

- quantile forecasts with validation-only conformal calibration;

- controlled missing-data and sensor-outage experiments;

- tree-model explainability and model-based scenario analysis; and

- an API, experiment metadata store and research dashboard foundation.



Supported development runtimes: Python 3.11–3.13 and Node.js 20.19+ (Node 22 LTS or newer recommended). Frontend dependencies are pinned in `frontend/package.json` and `frontend/package-lock.json`.



The repository starts without I-BLEND files. Run `python -m campus_forecast.cli download` to retrieve the official Figshare collection, verify sizes and checksums, safely unpack archives and write a manifest. Acquisition failures write a manifest and exit nonzero. The research runner requires verified source provenance and seven buildings; demo data cannot enter research reports.



## Quick start



```bash

python -m venv .venv

# Windows: .venv\\Scripts\\activate

# macOS/Linux: source .venv/bin/activate

python -m pip install -e .[dev]

uvicorn campus_forecast.api.main:app --reload

```



Open `http://127.0.0.1:8000/docs` for the OpenAPI interface. The API is intentionally useful before a dataset is supplied: it exposes the audit and metadata endpoints, while training endpoints return a clear data-availability or unit-semantics error until valid files and explicit energy measurement configuration are present.



Run both containers with `docker compose up --build`; the API is available at `http://127.0.0.1:8000` and the dashboard at `http://127.0.0.1:5173`.



For a local frontend development server:



```bash

cd frontend

npm ci

npm run dev

npm test

```



The production frontend check is `npm run build`. Backend checks are `python -m pytest -q` and `python -m ruff check src tests`.



For optional PyTorch, LightGBM and SHAP support:



```bash

python -m pip install -e .[dev,research]

```



## Dataset preparation



The source interval (one minute) and processed forecasting grid (ten minutes) are separate. The UI defaults to W instantaneous power, Wh targets, a one-minute source interval and complete-interval coverage. Verify column labels against acquired files. See [`docs/dataset-preparation.md`](docs/dataset-preparation.md) for acquisition, modality coverage and manual recovery.



Audit a directory without training a model:



```bash

python -m campus_forecast.cli audit --root data/raw/i_blend --output artifacts/reports/data-availability.json

```



After downloading and inspecting source columns, audit with explicit semantics, for example:



```bash

campus-audit --root data/raw/i_blend --output artifacts/reports/i-blend-audit.json \

  --source-unit W --semantics instantaneous_power --target-unit Wh \

  --expected-interval-minutes 1

```



Run `python -m campus_forecast.research` for the provenance-gated suite. Defaults are seeds 17/42/73, all four horizons, baselines, occupancy, seven transfer folds, probabilistic forecasting, robustness, explanations and coverage sensitivity. Use `--stages` and `--horizons` for documented subsets. Progress is saved to `artifacts/reports/research-suite.json`.



Run a small software-only demonstration:



```bash

python -m campus_forecast.cli demo --output artifacts/reports/demo-results.json

```



The demo is not an I-BLEND result and cannot be used by research-report generation.



## Research integrity



All forecasting splits are chronological. Scalers and imputers are fit on training observations only. Operational occupancy-aware forecasting consumes occupancy forecasts; actual future occupancy is available only through an explicitly named oracle diagnostic. Observed future weather is never used as an operational feature. Validation/calibration periods remain separate from final test periods.



Reported DECODE values are reference values from the cited paper, not results produced by this repository. The implementation records assumptions where the paper does not fully specify window construction, aggregation, or the original code path.



## Project map



| Area | Location |

| --- | --- |

| Data ingestion and audit | `src/campus_forecast/data/` |

| Leakage-safe preprocessing and windows | `src/campus_forecast/pipeline/` |

| Models and forecasting configurations | `src/campus_forecast/models/` |

| Metrics and experiments | `src/campus_forecast/evaluation/` |

| API and persistence | `src/campus_forecast/api/`, `src/campus_forecast/storage.py` |

| Frontend | `frontend/` |

| Tests | `tests/` |

| Methodology and limitations | `docs/` |



## Citations



Mishra, A., Lone, H. R., & Mishra, A. (2024). *DECODE: Data-driven Energy Consumption Prediction leveraging Historical Data and Environmental Factors in Buildings*. Energy and Buildings, 113950. DOI: [10.1016/j.enbuild.2024.113950](https://doi.org/10.1016/j.enbuild.2024.113950). Preprint: [arXiv:2309.02908](https://arxiv.org/abs/2309.02908).



Rashid, H., Singh, P., & Singh, A. (2019). *I-BLEND, a campus scale commercial and residential buildings electrical energy dataset*. Scientific Data, 6, 190015. DOI: [10.1038/sdata.2019.15](https://doi.org/10.1038/sdata.2019.15).



## Verified source acquisition and pilot



On 8 December 2026 all four official Figshare archives were downloaded, checked against published sizes and MD5 values, assigned SHA-256 checksums and safely extracted. The downloader tries the documented V3 schema and falls back to accessible official V2 item endpoints. This machine received HTTP 403 from V3 and successful V2 responses.



The original energy release covers August 2013 through December 2017. Occupancy covers February 2014 through November 2017. The released weather comparison file covers March–June 2018. With user authorization, official NOAA Indira Gandhi Airport observations for 2013–2017 supplement the original release. Experiments using these observations are an I-BLEND-plus-NOAA extension. Relative humidity is derived from measured temperature and dewpoint.



Run acquisition with `python -m campus_forecast.cli download` and `python -m campus_forecast.data.weather`. Run the small pilot with `python -m campus_forecast.research --pilot`. The complete matrix requires a successful pilot with the same source fingerprint. Inspect `artifacts/reports/research-pilot.json`, `research-pilot-results.json`, `i-blend-audit.json` and both download manifests for the current evidence. Completed pilot experiments are persisted in SQLite, prediction CSVs, loadable checkpoints and individual HTML reports.



The dashboard was tested against a live backend with persisted quantiles, SHAP, permutation importance, a calendar scenario and report generation. `CAMPUS_API_URL` can select a different local backend port when starting Vite. Final acceptance and remaining experiments are tracked in `docs/CURRENT_STATUS.md`.



The completed pilot uses 1–14 September 2016 and has nine completed tasks with no blocked tasks or software failures. The user approved a shared 90-day full-study cohort and chose to retain the current unrestricted models for a larger computer. The complete seven-building, four-horizon, three-seed matrix remains pending that execution environment. The prepared protocol records its actual selected dates and retains existing model settings.


## Exact versions and saved study files

`requirements-lock.txt` lists the exact package versions used. The saved dashboard models open only with the scikit-learn version that wrote them.

The study predictions are in `artifacts/study/896f681a9a8cb146`, outside Git. Everything except its `tables` folder is about 85 MB; `tables` is about 1.7 GB and can be rebuilt from the dataset. Check that the files, or a copy with or without `tables`, are unchanged:

```bash
python scripts/study_checksums.py
python scripts/study_checksums.py --folder path/to/copy
```

## Two-stage occupancy study

`docs/STUDY_PROTOCOL.md` fixes the design and selection rules. Run the stages in order:

```bash
python -m campus_forecast.study prepare      # matched training and validation rows
python -m campus_forecast.study select       # fast models; add --models random_forest decode_lstm
python -m campus_forecast.study freeze       # writes the selection once
python -m campus_forecast.study rehearse     # every analysis, on validation data
python -m campus_forecast.study check        # what still blocks the test stage
python -m campus_forecast.study test         # refuses to run until check passes
```

Completed results are skipped, so an interrupted stage can be restarted safely.

The test stage was run once on 25 December 2026. See `docs/STUDY_RESULTS.md` for the findings and `docs/CURRENT_STATUS.md` for what remains.

## Unrestricted full matrix


The user approved a shared 90-day study and retained the existing unrestricted models. The availability-selected period is 25 July–22 October 2017. Prepare its manifest with `python -m campus_forecast.research --analysis-days 90 --plan-only`. On the execution machine, acquire the verified sources, complete its pilot, then run `python -m campus_forecast.research --analysis-days 90`. The full matrix has not been executed locally.

Explicit study periods retain identical split boundaries across feature configurations. One-day few-shot budgets constrain labelled target timestamps and permit earlier historical input context. All adaptation labels and source fitting targets remain before target evaluation. The transfer baseline uses energy-only features.
