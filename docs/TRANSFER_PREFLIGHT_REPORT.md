# Academic Building transfer preflight

> **Historical report.** Some statuses below are out of date, including items marked blocked. See [current status](CURRENT_STATUS.md).

The bounded entry point calls the real `run_transfer_experiment` twice for target `acb`, seed 17, 10-minute horizon, 24-hour lookback and 1-day pooled adaptation, using linear regression for this bounded check. A is energy only and E uses daily seasonal-naïve occupancy predictions. The run expects source IDs `bh, db, gh, lb, lcb, srb`, writes A and E into separate directories and checks the source list. It inner-joins zero-shot predictions on exact issue/target/horizon/building keys and compares recorded Wh labels before calculating metrics. The configured period is 2–15 October 2017 IST, selected using energy-window availability within the approved study interval. The earlier 1–14 September 2016 candidate had zero eligible Boys Hostel source histories.

```powershell
$env:PYTHONPATH = 'E:\major\src'
.\.venv\Scripts\python.exe scripts/bounded_research_preflight.py transfer --output .venv/preflight/transfer
```

**Blocked before model fitting.** scikit-learn and its runtime dependencies are absent. No fitted transfer results, SQL rows, matched target metrics, or proof of six usable source-building cohorts were created this phase. The implementation's source mask excludes target rows and ends source labels at the target fold's cutoff. Target evaluation starts with labels strictly later than that cutoff. The zero-shot scaler fit is fed the same source-only mask. The seasonal forecaster uses historical target sensors available by issue time and never fits target energy labels. Full-history causal fill starts with no final training value when the supplied frame precedes the training end. The existing transfer service writes fold records and zero-shot predictions; pooled adaptation score rows remain in fold metadata. The fresh run will verify those expectations with the available sources.


## Verified energy-only availability

Cutoff 2017-10-13T21:30:00+05:30. Six source candidate counts were bh 1279, db 1230, gh 1251, lb 1570, lcb 1570, srb 1365. Academic Building had 302 energy-only candidate evaluation issues. The actual E feature cohort and both fitted folds remain unverified. The availability scan used stored duration grids and no prediction errors to select the interval. Evidence is in .venv/preflight/transfer-energy-cohorts.json and transfer-window.log.
