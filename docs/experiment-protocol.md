# Experiment protocol



## Core horizons



Raw power is expected at one-minute resolution. Coverage-qualified Wh targets use an interval-end ten-minute grid. Direct target vectors use 1, 6, 36 and 144 steps. A 24-hour lookback is default. Target windows crossing split boundaries are purged.



## Required configurations



| ID | Operational meaning |

| --- | --- |

| A | Historical energy only |

| B | Historical energy and known calendar |

| C | Historical energy, historical weather and known calendar |

| D | Historical energy, historical occupancy, historical weather and calendar |

| E | Historical energy, predicted future occupancy, historical weather and calendar |

| F | Actual future occupancy upper-bound diagnostic; never operational |



## Metrics



Point forecasts report MAE, RMSE, CV(RMSE), WAPE and R² per horizon. Probabilistic metrics include raw quantile pinball losses and calibrated interval coverage, width and Winkler score. P10/P50/P90 remain separate from calibrated bounds; coverage is not guaranteed. Scored forecasts are persisted for paired statistics and charts.



The resumable `python -m campus_forecast.research` workflow verifies source hashes and the seven-building audit before running baselines, occupancy and oracle comparisons, seven transfer folds with 1/3/7/14/30-day adaptation, quantiles, weather/occupancy/joint corruption, model explanations and coverage sensitivity. Time-series uncertainty uses day/block bootstrap. Paired feature comparisons are descriptive and non-causal.



## Reporting



Results are reported by building and horizon before aggregate summaries. Aggregate summaries should include mean, median, standard deviation and day/block bootstrap intervals where appropriate. Ten-minute rows are not treated as independent observations for statistical claims.



## Pilot gate and final execution



Run `python -m campus_forecast.research --pilot` after source acquisition and audit. The pilot uses the first audited building, seed 17, a 24-hour lookback and a ten-minute horizon. It evaluates the first fourteen days of candidate months and maximizes the smallest all-modality eligible chronological split count, with total eligible count as the tie-breaker. Model errors are not used for selection. The manifest records this deterministic availability-based selection.



The pilot runs energy-only Random Forest and DECODE-style LSTM, energy-plus-calendar Random Forest, configuration-D LSTM, standalone seasonal occupancy, predicted-occupancy and oracle Random Forest, probabilistic energy forecasting and a weather robustness case. Every successful experiment is persisted through the normal application storage path. Source-dependent blocked tasks and software failures remain distinct in the manifest. A successful same-fingerprint pilot gates the full matrix.



The full runner includes all six feature configurations in the baseline stage. All-modality ablations use a common source-coverage envelope before chronological splitting. Multiple annual files are combined into modality coverage before the intersection is calculated. Individual windows still require valid historical and target data. Planned seeds remain 17, 42 and 73 and horizons remain 10m, 1h, 6h and 24h.



Seed aggregation holds dataset/version, building, model, feature configuration, horizon, lookback, target unit, train/test periods, measurement semantics, coverage threshold and corruption settings fixed. Random seed fields are excluded from those grouping conditions. Paired comparisons join exact issue/target/horizon keys and check that target labels agree. Day and multi-day blocks account for serial dependence. Short pilot intervals provide few independent blocks and support no significance claim.



Each transfer suite has a condition-derived suite identifier. Completed fold counts and saved-run counts are scoped to that suite. A fold must have all six intended source buildings to count as a completed seven-building fold. Planned targets and failed folds remain in the suite manifest. Adaptation windows end before the common later target evaluation period.



The completed pilot uses 1–14 September 2016 and has nine completed tasks with no blocked tasks or software failures. The user approved a shared 90-day full-study cohort and chose to retain the current unrestricted models for a larger computer. The complete seven-building, four-horizon, three-seed matrix remains pending that execution environment. The prepared protocol records its actual selected dates and retains existing model settings.


## Larger-computer execution protocol

The user approved a shared 90-day study and retained the existing unrestricted models. The availability-selected period is 25 July–22 October 2017. Prepare its manifest with `python -m campus_forecast.research --analysis-days 90 --plan-only`. On the execution machine, acquire the verified sources, complete its pilot, then run `python -m campus_forecast.research --analysis-days 90`. The full matrix has not been executed locally.

Explicit study periods retain identical split boundaries across feature configurations. One-day few-shot budgets constrain labelled target timestamps and permit earlier historical input context. All adaptation labels and source fitting targets remain before target evaluation. The transfer baseline uses energy-only features.
