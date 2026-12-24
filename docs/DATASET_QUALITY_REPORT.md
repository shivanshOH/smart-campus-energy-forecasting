# I-BLEND dataset quality audit

## Local scope and integrity

The source files are under `E:\major\data\raw\i_blend` and `E:\major\data\raw\noaa_global_hourly`. The audit inventoried 67 files, including manifests, archives and packaging metadata. All 58 listed SHA-256 hashes and sizes matched. The four ZIP archives passed CRC checks, and every extracted archive member matched its listed size and CRC. The nine unlisted items are described in the inventory. Identical byte groups consist of package metadata and empty placeholders. The data files remained read-only.

The seven primary series use the mains files for Academic, Boys Hostel, Dining, Girls Hostel, Library, Lecture and Facilities. The archive also contains separate UPS and transformer meters, wide summaries that repeat readings, and availability masks. Keep those files separate when constructing a building demand target. Hostel mains coverage alone does not establish demand for separately metered UPS circuits.

| Source | Local rows | Local timestamp range, India time | Typical spacing |
|---|---:|---|---|
| Seven mains meters | 13,639,075 | 10 Aug 2013 to 31 Dec 2017 | 1 minute |
| Two hostel UPS meters | 3,988,789 | 10 Aug 2013 to 31 Dec 2017 | 1 minute |
| Three transformers | 5,469,707 | 26 Nov 2013 to 31 Dec 2017 | 1 minute |
| Seven occupancy series | 1,199,829 | 16 Feb 2014 to 3 Nov 2017 | 10 minutes |
| Released campus/airport comparison | 5,780 | 1 Mar to 29 Jun 2018 | 30 minutes |
| Five NOAA airport files | 87,624 | 1 Jan 2013 to 1 Jan 2018 IST | 30 minutes |
| Institute calendar | 1,614 | 1 Aug 2013 to 31 Dec 2017 | Daily |

NOAA ends on 31 Dec 2017 in UTC. The earlier approximate energy count did not specify a compatible file/meter denominator. Seven mains files are the denominator here. Released weather starts after the final energy timestamp and cannot support the 2017 weather models by itself.

## Measurement and missingness

Unix seconds include scientific notation and are converted to Asia/Kolkata for reporting. Published wall-clock calendar, weather and availability timestamps were interpreted in Asia/Kolkata for this independent audit. NOAA ISO observations were interpreted in UTC. The general loader defaults naïve text to UTC, so fixtures and format-specific data paths must preserve each source’s semantics.

`dataset_coverage.csv` reports gaps, invalid/missing values by numeric column, repeated timestamps, identical rows, zeros, negative values and min/P01/median/P99/max for the first numeric field. The row count includes all rows following the CSV header. Missing nominal slots count interior gaps on the declared cadence; they exclude time before a sensor starts and after it ends. Occupancy has 147,198 missing interior ten-minute slots and no duplicate timestamps. Its strictly positive reported counts require investigating whether missing timestamps include zero detected devices before treating gaps as zeros. The Lecture Building has median recorded mains power of zero and over two million absent voltage values. Preserve zero values and investigate meter status and building operation as a separate quality analysis. The observed mains upper tail includes readings around 142 kW. Quantiles identify unusual values for review, with no automatic rejection.

The source power is in watts. `data/units.py` uses elapsed seconds divided by 3,600. `data/coverage.py` splits integration segments at grid edges, limits support across gaps, and labels each ten-minute target at the interval end. The primary policy accepts 100% valid coverage. Sensitivity fits at 80%, 90% and 95% treat supported partial energy as partial, which changes both label completeness and sample membership. Document that distinction and report cohort sizes. Operational input imputation is chronological with bounded carry and a training-derived fallback. Metrics should explicitly identify measured, filled and forecast features.

## NOAA supplementary weather

Station 42181099999 is Indira Gandhi International Airport. The extension uses quality flags 1 and 5, strips the tenths-Celsius scaling, excludes missing sentinel values and rejects dewpoint above temperature. Relative humidity uses `100 × exp(17.67 × Td / (243.5 + Td) − 17.67 × T / (243.5 + T))`. In the raw files 838 observation rows have unusable air temperature, 1,141 have unusable relative humidity, and 5,889 repeat an observation timestamp. The loader gives priority to complete records and then METAR for simultaneous reports. Airport measurements are a proxy for campus weather. The study assumes reports were available at the observation timestamp. Historical receipt latency and a 2017 campus-vs-airport bias estimate remain unavailable.

Sources: [I-BLEND data descriptor](https://www.nature.com/articles/sdata201915), [Figshare collection](https://doi.org/10.6084/m9.figshare.c.3893581), [NOAA ISD field format](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf).



## Approved-period alignment

The exact-minute proxy counts right-ended bins with ten valid minute readings. NOAA uses right-ended bins and at most 30 minutes of carry-forward. Calendar supplies all 90 dates. Counts exclude median fallback and do not measure eligible rolling model windows.

| Building | Grid bins | Ten valid power readings | Observed occupancy bins | Recent NOAA humidity | All modalities |
|---|---:|---:|---:|---:|---:|
| acb | 12,960 | 12,306 | 12,960 | 12,891 | 12,252 |
| bh | 12,960 | 10,621 | 12,960 | 12,891 | 10,572 |
| db | 12,960 | 12,374 | 12,806 | 12,891 | 12,188 |
| gh | 12,960 | 12,873 | 12,960 | 12,891 | 12,804 |
| lb | 12,960 | 11,925 | 12,790 | 12,891 | 11,804 |
| lcb | 12,960 | 12,304 | 12,533 | 12,891 | 11,943 |
| srb | 12,960 | 10,474 | 12,839 | 12,891 | 10,341 |

NOAA reports reduced to 81,735 unique observation timestamps, with 80,847 usable humidity timestamps after ranking. Across seven mains files, the rescan found 2,334,845 nominal missing minutes within observed bounds, 13 missing power values, 1,860,981 zero power readings and no duplicate or unparsed timestamps. Scientific notation represented 270 mains timestamps.

## Historical energy count reconciliation

The difference of **2,534,901** comes from file selection and counting semantics. The older total was **2,310,568 wide timestamp rows × 7 logical building series = 16,173,976**, including absent feeds. The **13,639,075** figure counts rows in seven individual mains meter CSVs. Scientific-notation timestamps parsed successfully, with no duplicate mains or wide timestamps, so parsing and deduplication do not explain the difference. The acquisition manifest identifies the same release. Runtime loading requires both feeds for Boys Hostel and Girls Hostel, while the diagnostic mains count excludes backups.

The approved period contained 129,591 wide timestamp rows, or 907,137 logical building timestamps before filtering. Finite input counts per building were acb 123,101, bh 106,563, db 124,268, gh 129,043, lb 119,384, lcb 123,099, srb 110,252, totaling 835,710. A–F, probabilistic, LSTM and transfer use integrated wide-table power in Wh, then 100% valid bins and regular lookback/target windows. Sensitivity varies that threshold. Occupancy-only validation uses separately observed occupancy labels. A/E transfer and C/E/F use exact matched prediction keys for comparison. Scored denominators depend on feature configuration, time split and horizon.

At 24 hours the pre-weather, energy-only eligible test issues were acb 1801, bh 1525, db 1039, gh 1497, lb 1801, lcb 1801, srb 1513. The check used stored duration grids and actual project split masks, with 143 cross-boundary issues purged per boundary. Evidence is in .venv/preflight/cohorts/denominators.json and .venv/preflight/approved_energy_masks.json.
