# Post-migration software status

| Check | Historical evidence on disk | Fresh status |
| --- | --- | --- |
| Python suite | `artifacts/reports/final-software-validation.json` records **57 passed** on 8 December. The supplied history of **59 passed** lacks a matching transferred final log in the checked evidence. The old preflight pytest.log says pytest was absent at that attempt. The occupancy comparison record reports 3 focused tests passed and a later interrupted full run. | Blocked by unusable Python, and full test execution was outside this phase. |
| Ruff | 8 December JSON and comparison record say passed. The transferred preflight ruff.log is from a different attempt and says the module was absent. | Historical only. |
| Compilation | Prior environment report records compileall exit 0. | Historical only. |
| Five LSTM checkpoints | Component JSON carries SHA-256 and finite [1,1] reload results. | Five hashes match the historical values. Deserialization and inference remain pending. |
| Frontend | 7 tests and production build passed in historical validation, with bundle-size advisory. | Node/npm versions, lock and copied manifests/dist checked. Runtime tests/build pending. |
| SQLite | Historical reports describe read-only integrity and persistence checks. | Both databases passed read-only integrity and FK checks with unchanged hashes. |
| API startup | 8 December JSON reports startup succeeded; a later restoration log records missing FastAPI during that attempt. | Source inspection only. |

## Current source and portability

- `api/main.py` combines experiment record and forecast preview writes inside one `session.begin()` context. Storage writers leave that commit to the caller. A malformed-preview rollback test exists. Files produced before DB persistence have separate lifecycles.
- `reporting.py` writes a sibling temporary HTML file then replaces the destination. Component evidence confirms historical failure preserved the prior output. Fresh failure injection remains pending.
- The research runner defers API persistence import on the plan-only path, and scopes postprocessing to experiment IDs recorded for its suite. The energy prediction route retains the oracle diagnostic guard. Verify integrations with a disposable DB and artifact directory after the interpreter works.
- Backend source uses working-directory-relative defaults for data, artifacts and SQLite. The copied Python runtime and SQLite dataset registration are migration blockers. Historical absolute artifact references need a separate replay mapping. Keep new runs rooted consistently. Bind API tests to a throwaway file and check CSV/checkpoint loads from the configured artifact root.
- Frontend source uses relative API requests, Vite proxies /api to `CAMPUS_API_URL` or `http://127.0.0.1:8000`, and nginx proxies to `http://api:8000` inside Compose. Frontend source therefore appears portable with its configuration. Copied build and dependency files still need a runtime smoke check. WSL/Compose execution is optional to the Windows-native development path.

## Local security-review evidence

The transferred comparison JSON records: “Automatic approval review rejected the comparison and full pytest run after detecting a request to an untrusted Visual Studio telemetry host, with an unknown payload and no authorization to send it. No scored output was produced.” This is a saved description of the prior review. The originating process, exact host/address, payload, and whether anything was sent cannot be established from the checked local files. The evidence does not attribute the event to the project, operating system or editor.

The current session runs Codex in a managed Windows workspace-write sandbox with network restricted; Git reports its command identity as CodexSandboxOffline. That identifies the present execution boundary, while exact equivalence with the old GPT coding-app reviewer cannot be determined. During this audit, the command-level access denials were from CIM, WSL enumeration and Git ownership checks. No automatic approval-review rejection occurred in the current audit. Future execution remains subject to the active controls and should stop if the reviewer raises a warning. [Historical environment details](../ENVIRONMENT_RESTORATION_REPORT.md) · [Experiment inventory](POST_MIGRATION_EXPERIMENT_INVENTORY.md)
