# Current status

Updated 25 December 2026. This page replaces older status reports.

## Finished

- Seven-building occupancy study, with the test period opened once: `STUDY_RESULTS.md`.
- Correction of a 4.5 hour fault in the 2017 energy times: `ENERGY_CLOCK_CORRECTION.md`.
- Unseen-building, uncertainty, robustness, explanation and alert studies on the test period.
- Dashboard pages "Study results" and "Cross-building", reading saved evidence.

## Answer so far

Predicted occupancy gave no reliable improvement. Actual future occupancy, which is not available in real use, lowered error at 6 hours, so a better occupancy forecast is worth studying.

## Not finished

- Final report and presentation.
- The unrestricted full matrix is on hold and has not been run.
- The Explainability and Scenario pages use 14 demonstration models trained on August-September 2016 by `scripts/train_dashboard_models.py`. They are separate from the final study. Older pilot models do not load in the current environment and are not offered there.
- New runs started from the dashboard use August-September 2016 only, one at a time, so they cannot reach the October 2017 test period. Six-hour and 24-hour runs can take several minutes, and 24-hour quantile runs are refused.
- The Docker setup has not been tested with the current code.
- The dashboard replays saved data. It is not a live forecast.

## Do not use

- `docs/evidence/study-uncorrected-clock`: superseded, wrong energy times.
- The occupancy result of the October 2017 academic building transfer check: same fault.

## Rules from here

Do not tune models on the October 2017 test period. A changed model needs new data for a fair test.
