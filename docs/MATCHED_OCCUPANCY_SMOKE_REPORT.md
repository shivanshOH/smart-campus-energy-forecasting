# Matched C/E/F occupancy smoke

> **Historical report.** Some statuses below are out of date, including items marked blocked. See [current status](CURRENT_STATUS.md).

The benchmark config uses Academic Building (`acb`), seed 17, direct Random Forest at one ten-minute step, 24-hour lookback, and the fixed bounded period 1–14 September 2016 IST from the earlier pilot period selection. It follows the same chronological 70/15/15 split and 100% valid-duration power labels in Wh. E uses daily seasonal-naïve predicted occupancy keyed by building, issue timestamp, target timestamp and horizon step. F uses observed future occupancy and is diagnostic. C, E and F share historical weather and calendar fields. The prediction route checks both the requested mode and feature configuration before queuing oracle inputs.

## Commands and limits

```powershell
$env:PYTHONPATH = 'E:\major\src'
$env:LOKY_MAX_CPU_COUNT = '2'
.\.venv\Scripts\python.exe scripts/bounded_research_preflight.py cohorts --output .venv/preflight/cohorts-next
.\.venv\Scripts\python.exe scripts/bounded_research_preflight.py matched --output .venv/preflight/matched
```

The second command is ready for the complete project environment. Random Forest remains blocked by missing scikit-learn and its dependencies. There are no new C/E/F Random Forest predictions or MAE, RMSE, WAPE or R² scores. The saved A/E/F pilot was used only as historical context. `matched` saves each native model record separately, then checks unique common forecast keys, matching actual labels, per-day and overall metrics. Training retains each feature configuration's native eligible cohort, with exact denominators reported before interpreting results.

## Occupancy model recommendation

Use daily seasonal-naïve as the **provisional shared E estimator across horizons and for zero-shot transfer**. It has no fitted weights or checkpoint, uses only issue-time occupancy (previous day at the target clock time, with a latest-observation fallback), and reproduces the historical standalone pilot test MAE. The top-level learned implementation is direct HistGradientBoosting, one estimator per forecast step, with lagged occupancy and known calendar. Standalone learned fitting takes the requested seed. Integrated learned E refits on expanding daily blocks, freezes after training, can use carried-forward labels and currently records a default seed of 42. Request aliases do not represent separate LightGBM and histogram models. No learned occupancy checkpoint was found, and no comparable validation metrics for that variant were available here.

A last-observation rule is an important short-horizon comparator. On the observed September pilot occupancy validation endpoint, daily seasonal-naïve versus last-observation MAE was 51.57 versus 5.55 at 10 minutes (301 pairs), 51.92 versus 15.95 at 1 hour (296), 56.27 versus 54.42 at 6 hours (266), and 73.99 versus 73.99 at 24 hours (158). At the 24-hour endpoint both reference the issue-time occupancy. Retain the seasonal rule for the planned smoke so it agrees with the current transfer implementation, but require matched sweeps across buildings and horizons before claiming it is superior. Better occupancy MAE does not prove lower energy error. Evidence is in `.venv/preflight/occupancy-multihorizon.json` and `occupancy-validation.json`.

## Verified common cohort

The retry command with --output .venv/preflight/cohorts-retry exited 0. The actual project feature builder produced exactly **1,122 train, 302 validation and 303 test** issues for each of C, E and F. All 303 test keys intersected and their common C/E/F weather, calendar and energy-history columns were identical. Target timestamp sets were disjoint across train, validation and test. Split ends in IST were 10 September 19:00 for training, 12 September 21:20 for validation and 14 September 23:50 for testing. The 2,016-row window had 1,344 missing readings per weather field before causal carry and two missing readings per field after carry. No occupancy values needed imputation in this window. The cohort is comparable, while matched Random Forest metrics and per-day errors require fitting on a complete environment.

Evidence is in .venv/preflight/cohorts-retry/result.json. The first attempt left only denominator evidence after loss of exec-server transport. The successful retry used an isolated copy of the verified processed-grid cache and took 199.09 seconds at a measured peak working set of 577,564,672 bytes.
