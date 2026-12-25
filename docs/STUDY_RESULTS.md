# Occupancy study: final test results

Test period 9-22 October 2017, opened once on 25 December 2026. Code and frozen choices: commit `cd4cf3b`, study `896f681a9a8cb146`. All 924 expected results are present. Rules: `STUDY_PROTOCOL.md`. Source tables: `docs/evidence/study/test-*`.

## Main finding

**Predicted occupancy did not reliably improve the forecasts.** Average error fell slightly at every horizon, but the changes were inconsistent between buildings and not statistically significant.

| Ahead | Model | Occupancy estimate | Error change, 7 buildings | Buildings improved | Holm p | Without lecture building |
|---|---|---|---:|---:|---:|---:|
| 10 min | LightGBM change | E2 | -2.20% | 4 of 7 | 1.00 | -1.95% |
| 1 h | LightGBM change | E2 | -2.20% | 5 of 7 | 0.69 | -2.35% |
| 6 h | LightGBM change | E1 | -0.32% | 4 of 7 | 1.00 | -2.52% |
| 24 h | LightGBM | E2 | -0.72% | 4 of 7 | 1.00 | +0.24% |

The comparison is energy, weather and calendar with and without predicted occupancy. This shows no reliable benefit; it does not prove the effect is zero. Seven buildings and two weeks can only detect a large, consistent effect.

## Error relative to the best simple rule

Below 1.00 beats the better of "repeat the last reading" and "same time yesterday".

| Ahead | Calendar only (B) | + Weather (C) | + Predicted occupancy (E) | + Actual occupancy (F, diagnostic) |
|---|---:|---:|---:|---:|
| 10 min | 1.29 | 1.43 | 1.39 | 1.41 |
| 1 h | 0.95 | 1.07 | 1.04 | 0.99 |
| 6 h | 0.99 | 1.15 | 1.15 | 1.01 |
| 24 h | 1.60 | 1.63 | 1.62 | 1.42 |

**On average, C and E, the preselected comparison, did not beat the simple rules at any horizon.** Calendar only did so narrowly at 1 and 6 hours, but it was not the preselected main model and should not be presented as the chosen winner.

## Why test errors are worse than validation

The institute calendar marks 14-22 October as closed: 9 of the 14 test days, around Diwali. Buildings used less energy than in training, and most models predicted too much. The lecture building read zero for 83% of the 10-minute test rows, which inflates its ratios.

**Exploratory, chosen after seeing the results.** Six buildings, lecture building excluded, relative to the best simple rule in each window:

| Ahead | C, before the break | C, during the break |
|---|---:|---:|
| 10 min | 0.98 | 1.29 |
| 1 h | 0.74 | 1.33 |
| 6 h | 0.98 | 1.18 |
| 24 h | 1.10 | 1.85 |

There are only 2 to 5 pre-break days per building, so this explains the pattern but proves little.

## Secondary results

p-values in this section are not corrected for multiple comparisons.

- **Weather:** calendar only had lower error than calendar plus weather in all seven buildings at 10 minutes (7.7% lower) and 1 hour (10.5% lower), p = 0.016 each, and in six of seven at 6 hours.
- **Actual future occupancy (F):** 12.1% lower error at 6 hours, in all seven buildings, p = 0.016. At 24 hours it was 13.6% lower but in only four of seven. F is not available in real use. It suggests a better occupancy forecast might help at longer horizons; the two simple estimates did not capture that value.
- **Past occupancy (D) at 24 hours:** 3.8% lower error in all seven buildings, p = 0.016. This was not seen in validation (-0.6%, 4 of 7).
- **Occupancy added to calendar only:** -0.4%, -2.3%, +8.4% and +0.3% at the four horizons. The 6 hour figure comes from the lecture building (+60.6%); without it the change is -0.3%.
- **LSTM:** worse than the chosen model at every horizon (1.66 to 6.00 times the simple rule).

## Unseen buildings

Average ratio to the best simple rule over seven buildings, without occupancy (C):

| Ahead | No target data | 1 day | 3 days | 7 days | 14 days | 30 days |
|---|---:|---:|---:|---:|---:|---:|
| 10 min | 1.08 | 1.33 | 1.17 | 1.16 | 1.13 | 1.08 |
| 1 h | 0.93 | 0.96 | 0.91 | 0.90 | 0.88 | 0.82 |
| 6 h | 1.18 | 1.19 | 1.09 | 1.01 | 0.97 | 0.92 |
| 24 h | 1.24 | 1.42 | 1.26 | 1.09 | 1.10 | 1.07 |

- Shared models beat a model trained only on the new building when there were 1 or 3 days of data. By 30 days the local model was slightly better at 1, 6 and 24 hours, but not at 10 minutes.
- At 1 hour, a shared model beat the simple rule for a new building with no target training data.
- Predicted occupancy did not help new buildings: zero-shot error changed by +4.4%, +0.8%, +31.6% and +6.1%. The Facilities building drives much of this (+203% at 6 hours). Occupancy counts were not scaled for building size, which is a likely but untested cause.
- These models express energy relative to each building's previous day. The main models do not, so the two sets differ in method as well as training data.

## Uncertainty, robustness, explanation and alerts

- **Intervals:** calibrated 80% intervals covered 84-87% of readings, so they are slightly wide. Calibration improved 24 hour coverage from 75-76% to 84%.
- **Robustness:** average error rose by at most 1.6% in every damaged-data case. This partly reflects how little the models use weather and occupancy.
- **Explanation:** recent energy matters most up to 1 hour, and calendar most at 6 and 24 hours. Shuffling occupancy raised error by 2-6%. This describes the models, not cause and effect.
- **Alerts:** 8 without occupancy and 12 with it. There are no labelled faults, so accuracy is unknown.

## Limits

- One campus, seven buildings, one season, about two weeks of test data, mostly during a break.
- Energy times are corrected by 4.5 hours (`ENERGY_CLOCK_CORRECTION.md`).
- Smallest possible corrected p-value is 0.0625, so significance at 0.05 was never reachable for the main comparison.
- Weather and occupancy after the issue time are not used, except in F.
- Models were trained once and not refitted before the test period.
- The test period is now used. Any later model change needs new data for an unbiased test.
