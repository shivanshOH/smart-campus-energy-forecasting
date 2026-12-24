# Post-migration experiment inventory

The matched C/E/F, A/E transfer and 24-hour LSTM preflights survived. Scoring below reads saved predictions. No training, inference or checkpoint deserialization was performed.

| Saved comparison | Matched observations | Arm | MAE (Wh) | RMSE (Wh) | WAPE | R² |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Matched Random Forest | 303 | C | 304.285 | 486.229 | 5.034% | 0.966006 |
| | | E | 299.748 | 480.533 | 4.959% | 0.966798 |
| | | F | 303.298 | 488.280 | 5.018% | 0.965719 |
| A/E transfer | 157 | A | 183.053 | 246.979 | 4.985% | 0.548691 |
| | | E | 217.052 | 286.931 | 5.910% | 0.390871 |

The independently scored CSV rows have unique building/issue/target/step keys, finite numeric values and identical actuals across arms. Recomputed metrics agree with both result.json files.

| Evidence in .venv/preflight | Contents and audit result |
| --- | --- |
| matched-rf-final | result.json, matched CSV, three experiment JSON/forecast/checkpoint sets (C `6a344ad4a163df2e`, E `944fa536d86d2ca2`, F `392329991557aa5f`), E occupancy features and processed cache pair. Recorded checkpoint and prediction paths use E:; local counterparts exist. |
| transfer-final | result.json, matched CSV, A `cfd0cd8827750919` and E `89d0778e70cf7813` experiment records/forecasts, E occupancy features and seven processed cache pairs. Both records have null checkpoint_path, consistent with the saved transfer output contract. |
| lstm-24h / lstm-24h-retry | Both have result, experiment record, forecast and 33,237-byte checkpoint `c34b0c0585a9c4d4`. Retry additionally has independent-csv-check.json and fresh-process-reload.json. There are 23,040 unique prediction keys and finite actuals/forecasts for 160 issues × 144 steps. Fresh offline scoring of step 144 gave 2,726.776 Wh MAE and 3,348.283 Wh RMSE. Historical measurements in retry metadata were 113.35 s and 353.67 MiB, with replay error 0.0002421875 Wh. |
| occupancy-estimator-comparison | JSON and Markdown record automatic-review rejection; CSV contains only its header. Validation, test, cohort counts and recommendation fields are null. The single processed cache pair survived. |
| Manual comparison | `scripts/compare_occupancy_estimators_manual.py` is present and differs from the original only in the output directory name. Prior successful import with corrected PYTHONPATH is supplied history. No manual result directory was found. The script uses a fixed fresh path and creates it with exist_ok=False. |

The main artifacts directory contains 15 .joblib and five .pt checkpoints. All five .pt hashes match historical reload evidence. Historical pilot records and reports also survived, including the nine-task September 2016 pilot; see the frozen inventory and saved plan for scope. [Random Forest report](../MATCHED_OCCUPANCY_SMOKE_REPORT.md) · [Transfer report](../TRANSFER_PREFLIGHT_REPORT.md) · [LSTM report](../24H_BENCHMARK_REPORT.md) · [Frozen inventory](../FROZEN_EXPERIMENT_INVENTORY.json)

## Protocol preservation

The saved plan, protocol, frozen inventory and current runner agree on the fixed **25 July 2017 00:00 IST to 22 October 2017 23:50 IST** window, 24-hour lookback, 70/15/15 chronological split with cross-boundary target purging, seeds 17/42/73 and direct horizons of 1/6/36/144 ten-minute steps. The seven-building leave-one-building-out design uses six source buildings, zero-shot evaluation and pooled few-shot adaptation with 1, 3, 7, 14 and 30 days before target evaluation. The saved plan records full_matrix_executed=false. Current research.py SHA-256 matches the frozen inventory. That agreement verifies the recorded design; fresh masks, runtime eligibility and resume semantics still need validation.

| Arm | Inputs |
| --- | --- |
| A | Energy history |
| B | Energy and calendar |
| C | Energy, historical weather and calendar |
| D | C plus historical occupancy |
| E | C plus predicted future occupancy |
| F | C plus observed future occupancy, diagnostic only |

The standard transfer stage uses A; `transfer-occupancy` is an additional E/seasonal stage, outside the saved default stage list. Preserve that distinction in run manifests. Additive weather noise remains excluded from confirmatory scope. The combined-noise runner alias applies occupancy noise only and should be labelled accordingly. Existing missingness and outage conditions remain in scope. [Protocol](../experiment-protocol.md) · [Protocol comparison](../RESEARCH_PROTOCOL_DIFF.md)

## Next scientific decision

The pending Academic Building experiment compares A (energy only), E1 (energy plus daily seasonal-naïve occupancy) and E2 (energy plus last-observation occupancy). It uses Random Forest, seed 17, a 10-minute horizon and 24-hour energy lookback, 25 July through 7 August 2017 IST, and common chronological 70/15/15 cohorts. Weather and calendar are excluded from all three arms. Occupancy sources must be at or before forecast issue time. Each arm fits and normalises on its training partition. The script picks E1/E2 by minimum validation energy MAE, then RMSE, then estimator ID before evaluating test. Record whether A beats the selected occupancy arm and report all matched metrics and denominators. No result currently supports naming an estimator winner. Broader conclusions about error propagation and unseen-building generalisation require the matched, multi-building study. [Next steps](POST_MIGRATION_NEXT_STEPS.md)
