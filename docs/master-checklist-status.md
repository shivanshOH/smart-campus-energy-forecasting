# Master checklist status, 8 December 2026

> **Historical report.** Some statuses below are out of date, including items marked blocked. See [current status](CURRENT_STATUS.md).

The original four Figshare archives are acquired and verified. Seven buildings are audited. With explicit user authorization, NOAA airport observations for 2013–2017 supplement the released 2018 weather file. The current source fingerprint is `4b9a1a29f0c21ef6`. Original source files remain unchanged.

The aligned real-data pilot completed nine tasks for acb over 1–14 September 2016, seed 17 and a ten-minute forecast horizon. There are no failed or blocked tasks in the final pilot. Every energy task uses the same chronological train, validation and test boundaries. Actual predictions, normalizers, checkpoints, database records and HTML reports are persisted.

The full experiment matrix is prepared for a larger computer. The user approved a shared 90-day period and chose to retain existing unrestricted model settings. The availability-selected period is 25 July–22 October 2017. Seeds remain 17, 42 and 73 and horizons remain 10m, 1h, 6h and 24h. Full-study completion is pending execution on that machine.

| Original phase | Implemented and verified | Remaining for final research acceptance |
| --- | --- | --- |
| 1. Acquisition | Four original archives, official metadata, URLs, published sizes/MD5, SHA-256, safe extraction. V3 schema handling and official V2 fallback tested. Five NOAA annual files have a separate authorized-source manifest. | Reacquire or copy verified source files when moving to another computer. |
| 2. Source audit and units | Seven mapped buildings, exact source columns, one-minute power cadence, W to Wh conversion, ten-minute grids, source missingness, all seven energy-coverage exports and coverage-threshold counts. Original and supplemental weather dates/QC are recorded. | Model-performance sensitivity across thresholds remains in the full study. |
| 3. Baselines | A–F configurations, including D. Train-only Min-Max scaling, inverse metrics, genuine checkpoint reload. Actual A Random Forest/LSTM, B Random Forest and D LSTM pilot runs. | Complete persistence, seasonal-naive energy, regression, decision-tree and forest/LSTM baseline matrix across eligible buildings, horizons and seeds. Exact DECODE reproduction is not claimed. |
| 4. Occupancy | Expanding-window out-of-sample training features, strict fitted-target cutoff, issue-keyed persistence and future-mutation tests. Imputed future labels excluded from the oracle. Actual seasonal occupancy and predicted/oracle energy pilot runs. | Full occupancy-model/seed/horizon matrix and broad error-association evaluation. |
| 5. Transfer | Seven-fold orchestration, temporal restrictions, exact source-count validation, per-suite fold counts and few-shot label-budget semantics. Chronology and single-fold fixture integration tested. | All seven real folds, zero/few-shot scores, matrix and adaptation curves. No real completed fold is claimed. |
| 6. Probabilistic | Dedicated API/frontend action, quantiles, validation-only conformal calibration and per-step metrics. Actual ten-minute pilot and matched point comparison. | 1h, 6h, 24h and remaining building/seed comparisons. |
| 7. Robustness | Feature-aware corruption, test-period outages, unchanged fitting history, matched keys, requested/realized exposure, clean/corrupted CSVs and loadable clean checkpoint. | All missingness levels, outage durations, noise, modalities, buildings, horizons and seeds. Actual pilot covers one 5% weather case. |
| 8. Explainability | Actual forest impurity/permutation/SHAP and grouped attributions, horizon selection, loadable saved-model scenario workflow. Sequence tree attribution is explicitly unsupported. | Full-study building/horizon attribution and scenario interpretation. |
| 9. Dashboard | Actual quantiles/intervals, compatible point/quantile comparison, forecast refresh, per-suite completed counts, robustness configuration/exposure and checkpoint scenarios. Live backend/browser verified. | Display the larger-machine results after they are generated. |
| 10. Statistics | Conditions distinguish source version, building, model/features, horizon/lookback, units/semantics, coverage and corruption. Exact-key paired day/block comparisons and consumed-occupancy error association are persisted. | Multi-seed means, medians, standard deviations, uncertainty and sensitivity over the full study. Pilot data supports no significant-improvement claim. |
| 11. Software validation | Full Python suite, lint, clean npm installation, frontend interactions/build, backend/database startup and live persisted workflows. Focused split/transfer regressions also pass. | Repeat on the larger execution computer and capture its environment. |
| 12. Documentation/reporting | README, preparation, methodology, protocol, implementation plan, reproducibility matrix and this status file updated. Actual persisted pilot HTML reports generated. | Final seven-building results, computational measurements, failures/skips and research conclusions after full execution. |

## Evidence

- `artifacts/reports/i-blend-download-manifest.json` and `noaa-weather-download-manifest.json` record source acquisition.
- `artifacts/reports/i-blend-audit.json`, `energy-coverage/` and `energy-coverage-and-memory.json` record data quality and interval completeness.
- `artifacts/reports/research-pilot.json` records nine completed pilot tasks.
- `artifacts/reports/research-pilot-results.json` records actual metrics and identical-key comparison cohorts.
- `artifacts/reports/research-statistics.json` and the occupancy/energy error CSVs record dependent-sample summaries and descriptive association.
- `artifacts/reports/research-execution-plan.json` records the unexecuted 90-day full-study protocol.
- `artifacts/reports/runtime-environment.json` records the measured software environment.

## Interpretation and limitations

The Random Forest occupancy ablation uses 303 identical issue/target/horizon pairs. The pilot MAE values are A_energy_only 268.632 Wh, E_predicted_occupancy 301.489 Wh, F_oracle_occupancy_diagnostic 300.714 Wh. Predicted occupancy does not improve this small pilot over energy alone. The oracle is an information diagnostic and its fitted-model error is not guaranteed to be lower. Three test calendar days and one seed cannot establish general improvement.

NOAA airport weather and derived relative humidity are documented extensions. Observation-time availability is assumed, since historical reception latency is unavailable. The original release alone has no overlapping weather period. The pilot retains a 24-hour lookback, default DECODE architecture and twenty default epochs with validation-based early stopping. Integrated tree occupancy uses its fixed default seed 42, while the energy pilot seed is 17. Standalone learned occupancy runs now use their recorded experiment seed.

The measured computer has about 15.6 GiB physical memory. Full-period pooled calendar feature arrays alone were estimated at 9–11 GiB for 24-hour folds before normalization copies, targets and fitted forests. Those estimates concern the full source envelope. The approved 90-day study still requires memory/storage sizing for the unrestricted forests and all saved outputs. The user chose the larger-computer path. Earlier pilot attempts and their actual records are retained, while the final pilot manifest identifies the accepted aligned run.

## Validation outcome

The full Python suite passed 57 tests. Focused split-boundary and transfer label-budget regression checks passed. Ruff passed. A clean locked npm installation succeeded, seven frontend interaction tests passed and the production build passed with a bundle-size advisory. The backend, database persistence and live browser workflows were verified. Detailed evidence is in `artifacts/reports/final-software-validation.json`. Temporary validation servers were stopped after verification.
