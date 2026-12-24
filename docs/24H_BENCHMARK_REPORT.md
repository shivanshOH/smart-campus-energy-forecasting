# Bounded 24-hour benchmark

> **Historical report.** Some statuses below are out of date, including items marked blocked. See [current status](CURRENT_STATUS.md).

## Workload and commands

The benchmark uses the verified I-BLEND release, Academic Building, seed 17, a 24-hour direct 144-step target and a 24-hour lookback. It uses the fixed 14-day smoke window rather than the full study. Set `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2` and `LOKY_MAX_CPU_COUNT=2` for bounded CPU usage. Use one command at a time with a fresh output directory.

```powershell
$env:PYTHONPATH = 'E:\major\src'
.\.venv\Scripts\python.exe scripts/bounded_research_preflight.py lstm --output .venv/preflight/lstm-24h-next
.\.venv\Scripts\python.exe scripts/bounded_research_preflight.py forest24 --output .venv/preflight/forest-24h
.\.venv\Scripts\python.exe scripts/bounded_research_preflight.py probability24 --output .venv/preflight/probability-24h
.\.venv\Scripts\python.exe scripts/bounded_research_preflight.py transfer --output .venv/preflight/transfer
```

| Task | Current qualification |
|---|---|
| 24-hour Random Forest | Blocked by scikit-learn. |
| 24-hour quantile path | Blocked. Neither the scikit-learn fallback nor LightGBM is available. |
| Pooled single-fold A/E | Blocked by scikit-learn. |
| PyTorch LSTM | Passed the bounded 24-hour CPU LSTM case and checkpoint reload. Resource and metric results follow. |

The previous initial cohort/benchmark processes lost tool transport without producing final evidence. The retry uses a private copy of the existing processed cache and the loader verifies the cached bytes. The script records wall time, CPU time, Windows process peak working set, output bytes, forecast metrics and checkpoint reload status. No full-study runtime estimate is inferred from short preflight jobs.


## Measured 24-hour LSTM

The sequential retry command used scripts/bounded_research_preflight.py lstm --output .venv/preflight/lstm-24h-retry with two-thread settings. The run completed on PyTorch 2.15.0+cpu. The installed build has no CUDA support, so there was no GPU allocation by this case. End-to-end runner time was **113.35 s** with **116.31 CPU-s** (102.6% of one logical core on average). Model fit took **6.07 s**. Peak Windows process working set was **370,851,840 bytes** (353.67 MiB). Outputs grew by **3,432,101 bytes**, excluding the copied cache and the final summary JSON. The checkpoint was **33,237 bytes**. These measurements include data preparation and persisted outputs, with source setup and cache copy outside the runner timer.

The checkpoint reloaded and produced a finite 1 × 144 prediction. The new isolated forecast file contains **160 issues and 23,040 unique finite predictions**. An independent CSV check reproduced 144th-step MAE **2,726.776 Wh** and RMSE **3,348.283 Wh** within CSV serialization precision. The initial 1e-7 Wh tolerance was below the saved CSV precision. The rerun used a 1e-3 Wh absolute tolerance. In a fresh Python process, the checkpoint reproduced all 144 steps for one real issue within 0.000243 Wh of the saved CSV. Reload and inference took 3.00 s, and the fit recorded 17 epochs. See .venv/preflight/lstm-24h-retry/fresh-process-reload.json. Interrupted fitting resume and comparable 24-hour Random Forest, quantile and pooled tasks were not verified. No estimate of full-study time follows from this single LSTM case.

Evidence is in .venv/preflight/lstm-24h-retry/result.json and independent-csv-check.json. The model record, checkpoint and forecast CSV are in that isolated run's child directories.
