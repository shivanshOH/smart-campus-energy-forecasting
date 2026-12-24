# Execution hardware preflight

> **Historical report.** Some statuses below are out of date, including items marked blocked. See [current status](CURRENT_STATUS.md).

Measured on 22 December 2026 on the available Windows workstation.

| Check | Observed | Status |
|---|---|---|
| CPU | Intel Core i7-10750H at 2.60 GHz, 6 physical cores, 12 logical | Local bounded checks |
| Memory | 15.77 GiB total, 4.31 GiB available when sampled | Long-horizon pooled fitting unqualified |
| E: free disk | 390.91 GB (364.07 GiB) when sampled | Adequacy depends on measured per-run outputs and staging |
| GPU | GTX 1650 Ti, 4,096 MiB, NVIDIA driver 576.83 reporting CUDA 12.9 compatibility | PyTorch CUDA availability unverified |
| Python | 3.12 host interpreter, with NumPy. pytest, Ruff, pandas, FastAPI, scikit-learn, PyTorch, LightGBM and other project runtime components missing. Isolated install failed resolving the package index. | Blocked |
| Frontend | Local Node and installed Vite/Vitest dependencies; npm.cmd unavailable on PATH. Current test and build passed through Node. | Verified for local dependency tree |
| Parallelism | Forests default to `n_jobs=-1` and are cloned for every output step; quantile runtime depends on chosen backend. Windows must be measured for actual thread usage. | Bounded benchmark needed |

There are about 129 MB in the local checkpoint directory. The largest single pilot checkpoint is 12,345,667 bytes. Current prediction CSVs total approximately 1.37 MB, and SQLite is 1,875,968 bytes. These sizes reflect short records, including the one-step pilot. A 144-step Random Forest can fit up to 14,400 individual trees per model group, and pooled transfer repeats a model group per adaptation setting. Validation and test features, normalization copies, issue tables, attribution samples and saved CSVs add working memory and disk usage.

The default deduplicated schedule implies 82,488 direct energy estimator fits, 504 LSTM fits, 11,781 quantile estimator fits and 3,927 standalone occupancy tree estimator fits, plus successful expanding-window integrated occupancy fits, calibration, evaluation and reports. Existing runner recomputation can substantially increase actual fit counts. The deduplicated default includes 51,051 Random Forest heads, equivalent to up to 5,105,100 individual trees. The current runner would attempt up to 145,299 Random Forest heads if every scheduled case succeeds, equivalent to 14,529,900 trees, because it refits for aliases and clean robustness conditions. There is no supportable full-study wall-clock estimate before profiling. The previous runtime snapshot was from a different observed environment with 20 logical CPUs, so its figures are historical.

Preflight on the intended execution host should profile one representative 10-minute and 24-hour run, including RF C/E, pooled transfer, quantile backend and LSTM. Record peak committed and resident RAM, accelerator placement, CPU time, wall time, checkpoint/forecast bytes and reload time. Start with one heavy job and an explicit core/thread budget. Use separate output directories for concurrent workers only after validating artifact isolation, restart and merge behavior. Size disk for worst observed propagation and keep capacity for temporary checkpoint writes. Proceed only after measuring sufficient memory and storage headroom under the chosen schedule.

## Follow-up execution preflight

The isolated CPython 3.12.10 environment now imports NumPy 2.5.5, pandas 2.2.3 and PyTorch 2.15.0 from the local wheel cache. The bounded 24-hour CPU LSTM passed in 113.35 s with 353.67 MiB peak working set and successful fresh-process prediction replay. Refer to 24H_BENCHMARK_REPORT.md for timing boundaries and output sizes. The GTX 1650 Ti reported 3,774 MiB free out of 4,096 MiB. Driver capability does not qualify a CPU-only PyTorch build for GPU use. Random Forest, probabilistic and pooled transfer workloads need the complete dependency environment. Install the complete Windows CPython 3.12 wheel set or use a dependency-ready execution machine, then run the same bounded commands before sizing its full workload.
