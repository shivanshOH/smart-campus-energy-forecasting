# Implementation plan and current status



Updated: 2026-11-17.



## Stage 1 — research and repository audit



Status: implemented.



- The workspace was empty at project start.

- The DECODE arXiv HTML was reviewed. Reproducible details include a 70:15:15 chronological split, min-max normalization, 10-minute common resolution, occupancy/temperature/humidity/calendar features, and a one-layer 32-unit LSTM followed by two five-unit dense layers.

- The I-BLEND data descriptor was reviewed. Energy is released at one-minute resolution, occupancy at ten-minute resolution, weather is supplementary and limited, and calendar data is date-based.

- Ambiguities are recorded in `docs/methodology.md`.



## Stage 2 — ingestion and validation



Status updated on 8 December 2026. All four archives were acquired and the seven-building source audit passed.



- CSV/Parquet/JSON table loading with file-size and extension checks.

- Timestamp normalization to `Asia/Kolkata`.

- Alias-aware canonical schema mapping with original source columns preserved.

- Explicit W/kW/Wh/kWh and instantaneous/interval/cumulative semantics.

- Actual-interval power integration, one-minute-to-ten-minute energy coverage, gap handling and threshold metadata.

- Official collection downloader with SHA-256, Figshare MD5/size checks, traversal-safe extraction and failure manifest.

- Duplicate, gap, unit, range and missingness audits.

- Building-wise profiles and weather coverage reporting.

- No silent synthetic weather substitution.



## Stage 3 — DECODE baseline



Status updated on 8 December 2026. Source watts and the power column are verified. Real-data pilot models, normalization metadata and loadable checkpoints are persisted.



- Persistence and seasonal-naive baselines.

- Linear regression, decision tree and random forest direct multi-horizon baselines.

- Optional PyTorch DECODE-style LSTM with validation checkpoint selection, direct multi-horizon output and persisted architecture metadata.



## Stage 4 — occupancy integration



Status: expanding-window out-of-sample features and issue-time tests implemented; full benchmark pending actual data.



- Seasonal-naive occupancy and HistGradientBoosting occupancy forecaster.

- Issue-time-keyed out-of-sample occupancy predictions; future occupancy observations are never used for the predicted configuration.

- Energy configurations for energy-only, predicted-occupancy and oracle diagnostics.



## Stages 5–7 — transfer, probabilistic forecasting, robustness and explainability



Status: APIs, service workflows and resumable experiment runner are implemented; I-BLEND execution is gated by data availability.



- Seven-fold leave-one-building-out orchestration with later target period and pre-evaluation adaptation.

- Quantile forecasting and validation-only conformal calibration.

- Feature-verified weather, occupancy and joint corruption with common test keys and causal imputation.

- Persisted per-horizon permutation/tree/SHAP attribution and non-causal scenarios.

- Persisted scored forecasts, day/block intervals and paired comparison utilities.



## Stages 8–10 — dashboard, benchmark execution and reports



Status: dashboard/API workflows include probabilistic submission, calibrated bounds, completed transfer counts, compatible comparisons and controlled robustness modes. Research reports require manifest-verified I-BLEND data.



Next execution step after supplying I-BLEND is:



1. run and inspect the data availability report;

2. select valid common periods per building and weather configuration;

3. run the clean baseline suite;

4. run occupancy, transfer, uncertainty and robustness experiments;

5. generate reports containing actual persisted results and limitations.



## Verification status



- **Unit-tested:** prior execution reported 33 passing backend tests (before the final research-runner/documentation edits); the current resumed shell lacks a Python executable, so the full backend suite has not been rerun against the final tree.

- **Integration-tested:** prior execution passed service training/probabilistic/occupancy/API fixture tests; final-state rerun awaits Python availability.

- **Frontend-tested:** clean `npm ci`, five frontend interactions, and production build passed in this resumed turn.

- **Synthetic fixtures only:** all backend service/model integration scores are fixtures, never research results.

- **Downloader** completed official acquisition through accessible V2 endpoints after V3 returned 403. The final manifest contains four verified archives.

- **Real I-BLEND** has persisted pilot experiments. The authorized NOAA extension supplies contemporaneous airport weather. Full evaluation status is recorded in the pilot and suite manifests.



## Acquisition and research correction update, 8 December 2026



Official Figshare acquisition succeeded for all four archives. The seven-building audit now verifies the actual aggregate power table, source watts, one-minute cadence and observed modality dates. The user authorized NOAA airport observations for 2013–2017 after the original weather coverage gap was established. The extension has a reproducible downloader, QC-aware parser, source manifest and dataset fingerprint.



Implemented corrections include configuration D in the baseline matrix, common coverage selection, persistence of consumed occupancy features and observed labels, exclusion of imputed oracle labels, occupancy-error association wiring, stricter seed grouping, test-period robustness outages and realized exposure, per-suite transfer counts, actual dataset versions in API training requests, compatible saved-model scenario choices and atomic JSON persistence. Energy-grid caches are keyed by source fingerprint and explicit measurement configuration and verified with SHA-256 before reuse.



The pilot and its persisted records provide the current execution evidence. Full seven-building/four-horizon/three-seed evaluation, complete adaptation curves, all robustness cases and final statistical conclusions require completed experiment manifests. The status matrix records these independently from implementation and fixture tests.



The completed pilot uses 1–14 September 2016 and has nine completed tasks with no blocked tasks or software failures. The user approved a shared 90-day full-study cohort and chose to retain the current unrestricted models for a larger computer. The complete seven-building, four-horizon, three-seed matrix remains pending that execution environment. The prepared protocol records its actual selected dates and retains existing model settings.


## Larger-computer execution protocol

The user approved a shared 90-day study and retained the existing unrestricted models. The availability-selected period is 25 July–22 October 2017. Prepare its manifest with `python -m campus_forecast.research --analysis-days 90 --plan-only`. On the execution machine, acquire the verified sources, complete its pilot, then run `python -m campus_forecast.research --analysis-days 90`. The full matrix has not been executed locally.

Explicit study periods retain identical split boundaries across feature configurations. One-day few-shot budgets constrain labelled target timestamps and permit earlier historical input context. All adaptation labels and source fitting targets remain before target evaluation. The transfer baseline uses energy-only features.
