# Audit implementation and validation

> **Historical report.** Some statuses below are out of date, including items marked blocked. See [current status](CURRENT_STATUS.md).

## Changes made

- Added an explicit `transfer-occupancy` research CLI stage calling the existing seven-fold transfer service with configuration E and the parameter-free seasonal occupancy forecaster. This preserves the approved A transfer stage and separates the additional experiment and its run keys. Fold records retain their existing configuration-specific identities. The existing service performs pooled refits with 1/3/7/14/30 target label days.
- Deferred the API persistence import until after a plan-only return. Running plan-only no longer imports the API module that initializes SQLite. Plan-only still writes the audit and plan reports under the requested artifact root and retains the existing pilot/provenance gates.
- Restricted postprocessing to IDs recorded by the current suite, including transfer folds. Historical pilot and interactive runs no longer enter an active suite merely because they share a source fingerprint. An isolated statistics stage with no previously evaluated suite records has no input.
- Closed the oracle diagnostic bypass in `/api/energy/predict`. The route checks both occupancy mode and the requested feature configuration before queueing. Added a FastAPI regression case.
- Recalculated source coverage and integrity separately from the application, checked SQLite read-only and independently scored saved pilot forecasts. Created a frozen audit matrix with clear fit/forecast/evaluation accounting and an explicit optional transfer extension.

## Current validation

| Check | Result |
|---|---|
| Frontend Vitest | 7 passed using locally installed Vitest through Node |
| Frontend production build | TypeScript and Vite passed, main bundle advisory |
| Source archive/manifest verification | 58 matches, 4 archives passed CRC and all extracted entries matched |
| SQLite read-only | Integrity OK, no foreign-key violations, synchronized experiment IDs |
| Pilot matched scoring | Recomputed A/E/F MAEs from 303 forecast keys and identical actual labels |
| Python tests and Ruff | Initial invocation failed because modules are absent. Isolated dependency installation failed at package-index DNS resolution. |
| Isolated orchestration and oracle checks | Mocked runner verified plan-only import order, both transfer stages, scoped reporting and resume. Five direct route cases checked rejection and allowed modes with dependency stubs. Python sources compile. |
| Backend health/integration and checkpoint reload | Blocked by missing Python dependencies. Use a separate SQLite file for API validation. |

The runner and API changes require an actual integration pass before relying on either for execution. Weather noise remains explicitly outside implemented coverage. The experiment inventory documents duplicate work in the current runner; changing its execution scheduling requires matched-cohort regressions. Full matrix execution did not start.

