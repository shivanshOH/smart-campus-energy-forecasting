# Full study readiness

> **Historical report.** Some statuses below are out of date, including items marked blocked. See [current status](CURRENT_STATUS.md).

**Blocked.** The local sources pass archive and manifest checks. The saved pilot provides usable descriptive evidence. Current Python validation, matched primary cohorts, execution benchmarking and protocol isolation remain open. No full-study metrics were created.

| Gate | Outcome |
|---|---|
| Verify local data and archives | Passed. Weather coverage relies on the separate NOAA airport extension. |
| Recompute accepted pilot matched errors | Passed. 303 matching A/E/F target pairs with three target dates. |
| Rerun software validation | Frontend passed. Python tests, Ruff, API health/integration, migration fixture and checkpoint reload are blocked by the environment. |
| Freeze exact cohort and C/E/F settings | The isolated runtime plan uses the exact approved endpoints. Actual feature eligibility and scored cohorts remain separate gates. |
| Validate transfer | A runner and separate seasonal-occupancy E stage exist. Real fold smoke runs remain pending. |
| Freeze robustness conditions | Weather missingness and outages remain. Additive weather noise is excluded from the confirmatory recommendation. |
| Verify time, memory and storage | Hardware sampled. Representative long-horizon runs and restart/reload are pending. |
| Statistical and final-report acceptance | Pending full scored results, paired comparison and final uncertainty analysis. |

## Next commands

On a dependency-ready host, use the repository root. Run software tests with an isolated database, and resolve the gates above before running any full matrix. The existing historical database can be copied for migration and load testing.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev,research]'
$auditRunRoot = Join-Path (Get-Location) 'artifacts/audit-validation'
New-Item -ItemType Directory -Force $auditRunRoot | Out-Null
$env:CAMPUS_ARTIFACT_ROOT = $auditRunRoot
$env:CAMPUS_DATABASE_URL = 'sqlite:///' + (($auditRunRoot -replace '\\','/') + '/validation.db')
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
```

To recheck the cohort without fitting the matrix, copy the completed pilot manifest to a fresh artifact directory on this workspace and use plan-only. On a different path or machine the provenance gate may require a new isolated pilot because the current source fingerprint includes source paths.

```powershell
$planRoot = Join-Path (Get-Location) 'artifacts/audit-plan'
New-Item -ItemType Directory -Force (Join-Path $planRoot 'reports') | Out-Null
Copy-Item artifacts/reports/research-pilot.json (Join-Path $planRoot 'reports/research-pilot.json')
.\.venv\Scripts\python.exe -m campus_forecast.research --artifact-root $planRoot --analysis-days 90 --plan-only
```

Read `research-execution-plan.json` under the new report path and require exactly 25 July 2017 00:00 through 22 October 2017 23:50 India time. A bounded single-fold transfer smoke should use the service function with `target_building='acb'`, seed 17, an explicit period, and its own output directory. The new `--stages transfer-occupancy` entry is for the seven-fold E stage, so the single-fold preflight should call `run_transfer_experiment` directly.

## Follow-up decision

**Full study remains blocked.** The isolated plan completed with the approved timestamps, seeds, horizons and historical source fingerprint. Actual energy-duration split checks passed on all seven buildings. The dataset discrepancy is resolved. Full Python integration, matched C/E/F Random Forest results and the actual A/E transfer fold still require the missing dependencies. The bounded 24-hour LSTM passed with checkpoint replay. The C/E/F feature audit matched 303 target keys, with Random Forest scoring blocked. The four follow-up reports record measured results and blocked checks.

Next run the following command in the existing isolated environment when the declared packages are accessible.

    .\.venv\Scripts\python.exe -m pip install -e '.[dev,research]'

Use the isolated validation database and run pytest before the bounded smoke commands. No full matrix ran.
