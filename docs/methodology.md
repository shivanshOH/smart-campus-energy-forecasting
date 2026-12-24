# Methodology, assumptions and research boundaries



## DECODE foundation



The primary methodological reference is Mishra, Lone and Mishra, *DECODE*, Energy and Buildings (2024), DOI 10.1016/j.enbuild.2024.113950. The paper uses historical energy, occupancy, temperature, humidity and calendar features, a chronological 70:15:15 split, min-max normalization and comparisons among linear regression, decision tree, random forest and a 32-unit LSTM. The LSTM is reported with RMSProp, batch size 64 and 20 epochs, followed by two dense layers of five units each.



The paper does not fully specify every production detail needed for exact reproduction, including all window boundaries, exact energy aggregation semantics, missing-row policy, random seeds and checkpoint selection. This implementation therefore calls its model **DECODE-style**, records each assumption in experiment metadata, and does not claim exact reproduction.



## I-BLEND facts relevant to this implementation



The I-BLEND data descriptor reports seven buildings: Academic, Lecture, Library, Dining, Facilities, Boys dormitory and Girls dormitory. Energy files contain Unix timestamps and power-related measurements at a released one-minute alignment. Occupancy is supplied at ten-minute resolution. Weather coverage includes nearby-station half-hourly observations and a four-month local logger, rather than guaranteed full 52-month building-aligned weather coverage. Calendar data is date-based.



## Common grid and aggregation assumptions



- Default grid: ten minutes, matching occupancy resolution.

- Energy: W instantaneous readings are integrated over actual elapsed intervals into Wh. Interval-end timestamps show when each target becomes known. Coverage thresholds determine which totals enter evaluation; power is not averaged and labelled energy.

- Occupancy: maximum in each ten-minute bin, matching the I-BLEND descriptor’s documented downsampling procedure.

- Weather: time-aware alignment/resampling only within observed coverage; no synthetic values are inserted.

- Calendar: date join and forward use of only known calendar fields.



The current implementation requires explicit `EnergyMeasurementConfig` semantics, source interval, target unit, gap policy and minimum coverage. Numeric magnitude is never used to infer units. The runner records sensitivity at 80%, 90%, 95% and 100% coverage.



## Operational information boundary



At issue time `t`, a deployment forecast can use observations at or before `t`, known future calendar attributes, and an archived weather forecast if one is explicitly supplied as such. It cannot use observed future weather or future occupancy. The oracle occupancy configuration exists only as an upper-bound diagnostic and is rejected by operational prediction APIs unless explicitly marked diagnostic.



Tree occupancy training features use expanding issue-time blocks; every fitted label precedes its prediction issue. Warmup uses causal seasonal naive, while validation and test forecasts use the complete permitted training partition and only occupancy history available at the issue. LSTM normalization is fitted on training windows and targets, applied unchanged to validation/test, and energy outputs are inverse transformed before metrics.



Transfer folds share a fixed later evaluation period. Source labels end before evaluation begins; adaptation examples precede that period. Zero-shot excludes labelled target data from fitting while allowing historical target context during inference.



## Report language



Measured values, model predictions, calibrated empirical intervals and model-based what-if scenarios are stored as separate concepts. Prediction intervals are empirical/calibrated on the selected calibration data and are not guarantees. Scenario changes are not causal estimates or evidence of actual energy savings.



## Verified source interpretation and controlled comparisons



The primary DECODE-style feature reference is configuration D, historical energy plus historical occupancy, weather and calendar. Configurations A–F are explicit ablations. A contains energy alone, B adds calendar, C adds weather, D adds historical occupancy, E uses predicted future occupancy with historical weather and calendar, and F uses observed future occupancy as an oracle diagnostic. Every configuration retains historical energy. Future observed weather is excluded.



The released I-BLEND weather comparison covers 2018, while electrical observations end in 2017. The user authorized NOAA airport observations for 2013–2017 as an additional measured source. Results with this extension require the I-BLEND-plus-NOAA designation. Airport weather, derived humidity, assumed observation availability and differences from the original DECODE implementation limit reproduction claims.



Oracle features require an observed future occupancy label. A causal fill does not establish an oracle label. Energy-training occupancy features use expanding-window out-of-sample forecasts with strictly earlier fitted target timestamps. The exact occupancy forecasts consumed by an energy experiment are persisted and keyed by building, issue time, target time and horizon. Their errors are joined to downstream energy errors for descriptive association. This association does not establish causality.



Native experiment metrics retain their eligible test rows. Controlled occupancy ablations additionally use the intersection of issue/target/horizon keys across energy-only, predicted and oracle experiments. Reports identify the matched cohort and its size. Point and quantile comparisons require matching source versions, target units, feature settings, periods and evaluation sample hashes.



Robustness corruption is placed within the evaluated test period. Records distinguish requested sensor corruption, changed sensor cells, changed model input cells, affected matched issues and resulting degradation. Clean and corrupted prediction files are both retained. Causal imputation is fitted on permitted training history.



The 14-day pilot selects its period by input completeness before examining model error. Its short evaluation period supports software and workflow validation. Broad performance claims require the planned buildings, horizons, seeds and dependent-sample statistical analysis.



The completed pilot uses 1–14 September 2016 and has nine completed tasks with no blocked tasks or software failures. The user approved a shared 90-day full-study cohort and chose to retain the current unrestricted models for a larger computer. The complete seven-building, four-horizon, three-seed matrix remains pending that execution environment. The prepared protocol records its actual selected dates and retains existing model settings.


## Larger-computer execution protocol

The user approved a shared 90-day study and retained the existing unrestricted models. The availability-selected period is 25 July–22 October 2017. Prepare its manifest with `python -m campus_forecast.research --analysis-days 90 --plan-only`. On the execution machine, acquire the verified sources, complete its pilot, then run `python -m campus_forecast.research --analysis-days 90`. The full matrix has not been executed locally.

Explicit study periods retain identical split boundaries across feature configurations. One-day few-shot budgets constrain labelled target timestamps and permit earlier historical input context. All adaptation labels and source fitting targets remain before target evaluation. The transfer baseline uses energy-only features.
