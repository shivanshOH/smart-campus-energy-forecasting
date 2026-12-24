# Two-stage occupancy study protocol

Written 25 December 2026, before any validation or test score from this study was viewed.

## Question

Does occupancy information improve building electricity forecasts, and does it help on buildings the model has not seen? The study may answer "no".

## Design

- **Data:** verified I-BLEND with NOAA weather, 25 July to 22 October 2017, seven buildings, 10-minute energy in Wh.
- **Split:** chronological 70/15/15 per building. No target crosses a boundary.
- **Horizons:** 10 minutes, 1, 6 and 24 hours. Each is scored at its **end point**, with one direct model per horizon.
- **Matched rows:** all feature sets use the same issue times for training and scoring.
- **Feature sets:** A energy; B adds calendar; C adds weather; D adds past occupancy; E1 and E2 are C plus predicted future occupancy; F is C plus actual future occupancy.
- **Occupancy estimators:** E1 repeats the same clock time yesterday. E2 repeats the latest reading.
- **F is diagnostic only.** It cannot be selected or presented as an operational result.
- **Models:** ridge, LightGBM, LightGBM predicting the change from the latest reading, random forest and the DECODE-style LSTM.
- **Naive baselines:** latest reading, and same clock time yesterday. Every result is reported against them.
- **Seeds:** 17, 42 and 73 for random forest and LSTM in the test stage. Validation uses seed 17. The other models are deterministic here.

## Selection rules (validation data only)

1. **Model, per horizon:** the learned model with the lowest average MAE ratio on feature set C. Each building's MAE is divided by its better naive baseline, then averaged equally over buildings. C contains no occupancy, so this choice does not favour occupancy.
2. **Estimator, per horizon:** E1 or E2, whichever has the lower average MAE ratio with that model. If they are exactly equal, use E2.
3. The choices are written to a selection file with status `frozen` and committed. The code will not build test rows before that.

## Test analysis (run once)

- **Primary:** chosen estimator against C, for each horizon. Report the average percentage MAE change over buildings, the number of buildings improved, a day-block bootstrap interval per building, and an exact sign-flip test over the seven buildings with Holm correction over four horizons.
- **Secondary:** D against C, F against C, and each model against the naive baselines.
- **Transfer:** leave one building out, zero-shot and 1, 3, 7, 14 and 30 days of target labels, always compared with a model trained only on those same target days.
- Null and negative results are reported in the same way as positive ones.

## Supporting studies

Added 25 December 2026, still before any score was viewed. All use the frozen choices and are rehearsed on validation data before the test period is opened.

- **Uncertainty:** LightGBM P10/P50/P90 for C and the chosen estimator, predicting the change from the latest reading. The 80% interval is conformally calibrated on the validation period for test scoring, and on the last fifth of training for the rehearsal. Report coverage, width and Winkler score before and after calibration.
- **Robustness:** the chosen model is trained on clean data and scored on damaged weather, occupancy or both. Cases are 5, 10, 20 and 30% missing readings, 6 and 24 hour outages, and occupancy noise with standard deviation 5. A lost reading is replaced by the last one received. Results average three random draws.
- **Explanation:** error increase when a whole input group is shuffled between rows. This describes the model, not cause and effect.
- **Alerts:** three or more consecutive readings on the same side of the calibrated 10-minute interval. The data has no labelled faults, so only alert counts can be reported, not accuracy.

## Amendment after validation, before testing

Validation scores showed B (calendar only) ahead of C (calendar and weather) at every horizon for LightGBM. Comparing occupancy only on top of weather could therefore understate it. One **secondary** comparison was added: B plus the chosen occupancy estimate against B. The primary comparison and selection rules did not change.

The first transfer rehearsal was discarded. Each row was scaled by its previous-day mean, and the lecture building reads zero for about 60% of the training period, so near-zero days produced relative targets up to 675 and corrupted every pooled model. Rows are now weighted by their squared scale, which makes the fit minimise Wh error, and transfer uses the LightGBM form chosen for each horizon. The discarded results are kept locally in `transfer-validation-flawed-scaling`.

Because the lecture building's many zero readings make its percentages fragile, the primary comparison is also reported without it as a sensitivity check.

## Restart after the clock correction, before testing

The rehearsal exposed a 4.5 hour fault in the 2017 energy timestamps (see `ENERGY_CLOCK_CORRECTION.md`). Validation, selection and rehearsal were repeated from the start on corrected data with the same rules, including the weather-free comparison. The earlier selection is void.

## Known limits

- With seven buildings the smallest possible two-sided p-value is 0.016, which becomes 0.0625 after Holm correction over four horizons. Corrected significance at 0.05 is therefore not reachable. Effect sizes and consistency matter more than p-values.
- About two weeks of test data in one season.
- Calendar months in the test period are barely represented in training.
- The LSTM stops early on the last fifth of training rows, not on validation data.
- **Earlier exposure:** a December transfer check scored the academic building on 13-15 October 2017, inside this study's test period. Those 157 rows were seen for 10-minute linear models. They were not used to set the rules above.
- This is a bounded study at horizon end points. It does not replace the unrestricted full matrix, which has not been run.
