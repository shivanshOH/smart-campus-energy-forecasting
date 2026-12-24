# Post-migration integrity report

**24 December 2026 · Project root `C:\Users\ASUS\Desktop\major`**

The workspace appears substantially intact. README, pyproject.toml, src/campus_forecast, frontend, scripts, tests, docs, data, artifacts and .git all coexist at this root. No nested major/major extraction was found. The migration ZIP was absent from the workspace and no matching major ZIP was found in the checked Desktop and Downloads locations. An archive-level completeness statement requires the migration ZIP or a source-machine inventory. The four dataset ZIPs were verified separately. [Dataset report](POST_MIGRATION_DATASET_REPORT.md)

| Tree | Regular files before audit | Evidence |
| --- | ---: | --- |
| src | 126 | Package modules present, including API, storage, processing, models and evaluation. Count includes copied bytecode. |
| scripts | 6 | Bounded preflight and both occupancy comparison scripts present, plus copied bytecode. |
| tests | 46 | Ten Python test and configuration sources plus copied bytecode. |
| docs | 24 | Protocol, methodology, readiness reports, historical audit, data inventory and frozen matrix present. |
| data | 96 | 67 raw files and 14 verified processed CSV/sidecar pairs plus a placeholder. |
| artifacts | 153 | Production SQLite, 23 parseable experiment records, predictions, checkpoints and reports. |
| frontend | 12,431 | React source, manifests, copied dependencies and dist bundle. |
| .venv | 35,037 | Python launcher, package metadata, wheelhouse and historical preflights. |
| .git | 113 | HEAD, main ref, index, logs and object files present. |

The JSON files inspected under artifacts, processed data and preflight parsed successfully. The expected empty files in the audited project trees were five .gitkeep placeholders and two empty LSTM console logs, with separate result files available. The comparison CSV is header-only, consistent with the recorded review interruption. The LSTM original and retry contain byte-identical prediction CSV, checkpoint and processed Academic Building CSV, with distinct run summaries. Raw duplicates documented in the previous inventory are archive packaging files and placeholders. No unexpected duplicate project root was found. Repository-wide byte identity and arbitrary truncation outside the manifest-backed checks remain unverified. [Experiment inventory](POST_MIGRATION_EXPERIMENT_INVENTORY.md)

## SQLite

Both `artifacts/campus_forecast.db` and `.venv/preflight/validation/copied-fixture.db` passed SQLite `PRAGMA integrity_check` and had zero foreign-key violations in read-only sessions. Each had 1 dataset, 0 rows in the standalone buildings table, 23 experiments and 864 forecast preview rows. All 23 production experiment IDs match the on-disk JSON records. The production SHA-256 was `420568cc219adf4f70304283ccb6bce206e8cbdb898f8c7bb3686e4781cde6f9`, equal to the historical component record. Both database hashes stayed stable across inspection.

The dataset row points to `C:\Users\ASUS\Desktop\omnirush\major\data\raw\i_blend`. API handlers pass the stored root into dataset loading. Inspect or re-register the current dataset in a disposable DB during validation. Production checkpoint and prediction metadata inspected use working-directory-relative paths. Several preflight JSON records still point to `E:\major` even though their files are at matching relative locations here. Use a verified, containment-checked mapping for historical replay and preserve original metadata.

## Git and migration references

HEAD points to `refs/heads/main`, whose stored commit is `4899bb55ba0c527d6f79b1f8c8243507262cb347`. Git returned `fatal: detected dubious ownership in repository at 'C:/Users/ASUS/Desktop/major'` for the sandbox identity. Working-tree status and repository object validation remain pending under the repository owner. Git trust settings were left intact.

Historical docs show `E:\major`; the Python launcher and metadata reference the previous DELL user and drive. Acquisition records use the historical omnirush path as identity; runtime relocation is covered in the dataset report. No active project .env override was found in the checked locations or relevant environment variable names in the audit shell. Relative API storage defaults and frontend proxy settings are documented in the software report. [Environment report](NEW_LAPTOP_ENVIRONMENT_REPORT.md) · [Software status](POST_MIGRATION_SOFTWARE_STATUS.md)
