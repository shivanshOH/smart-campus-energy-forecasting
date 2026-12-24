# Dataset preparation guide

## I-BLEND source

Obtain I-BLEND from the dataset citation associated with the Scientific Data article:

Rashid, Singh & Singh (2019), DOI `10.1038/sdata.2019.15`, data citation `10.6084/m9.figshare.c.3893581`.

The source files are not bundled in this repository. Run `python -m campus_forecast.cli download`. On failure, inspect `artifacts/reports/i-blend-download-manifest.json` for the endpoint and retry link. The authors' site links the Figshare share [81dd79198b0005019432](https://figshare.com/s/81dd79198b0005019432). Old Google Drive links may be unavailable.

## Recommended layout

```text
data/raw/i_blend/
  energy/
    Academic.csv
    Lecture.csv
    ...
  occupancy/
    Academic.csv
    Lecture.csv
    ...
  weather.csv
  calendar.csv
  metadata/                    # collection records and acquisition manifest
```

The CLI also accepts a flat directory and reports candidate files; explicit API/ Python paths are preferred when filenames are ambiguous.

## Accepted canonical fields

After alias mapping, each table should expose:

- `timestamp`
- `building_id` for multi-building files, or an explicit building argument
- `energy_wh` or `power_w` for energy/power records
- `occupancy`
- `temperature_c`
- `humidity_pct`
- `working_day` and `high_activity` for calendar data

The loader recognizes common aliases such as `Timestamp`, `time`, `unix_timestamp`, `Power`, `power (watts)`, `Temperature`, `Humidity` and `Occupancy`. It does not guess physical units from magnitude. Record the source unit in the audit metadata and use an explicit conversion when needed.

## Explicit energy measurement configuration

Every energy audit/training request must declare the source semantics. For the published I-BLEND power files, a request may look like:

```json
{
  "source_unit": "W",
  "semantics": "instantaneous_power",
  "target_unit": "Wh",
  "source_column": "Power (watts)",
  "expected_interval_minutes": 1,
  "irregular_interval_policy": "reject_gaps",
  "gap_factor": 1.5,
  "last_interval_policy": "drop",
  "minimum_coverage": 1.0
}
```

I-BLEND's paper describes power in watts and one-minute alignment. Inspect the acquired CSV to confirm exact labels. The one-minute source and ten-minute Wh target grid are distinct. Integration uses elapsed time; each grid interval reports expected, observed and valid duration, coverage, partial energy and completeness. Incomplete totals are excluded at the configured threshold, and long gaps are bounded.

## Audit before training

```bash
campus-audit --root data/raw/i_blend --output artifacts/reports/i-blend-audit.json
```

Without `--source-unit` and `--semantics`, this command deliberately reports unresolved energy semantics. Add the explicitly verified source configuration before running research experiments.

Inspect source columns, timestamp conversion, measurement frequency, duplicates, gaps, all seven building IDs and modality-specific periods. Weather-dependent experiments are restricted to measured weather overlap. If acquisition is inaccessible, manually supplied files remain unverified until hashes match the official manifest.

## Optional external validation

`campus_forecast.data.external.load_bdg2_energy` exposes an energy-only adapter for Building Data Genome 2. It does not fabricate or infer occupancy and its metrics must remain a separate external-dataset result. `load_uci_occupancy` supports a supplemental room-level occupancy experiment; it is not campus-scale occupancy and must not be merged into I-BLEND scores.

## Verified original files and authorized weather extension

The official collection contains `energy_dataset.zip` (589226996 bytes), `IIITD_occupancy_dataset.zip` (4364867 bytes), `weather_comparison.zip` (47862 bytes) and `iiitd_calender_schedule.zip` (8206 bytes). Their original bytes and extracted filenames are preserved under `data/raw/i_blend`. The manifest records item IDs, URLs, MD5, SHA-256, sizes, retrieval dates and extraction outcomes.

Operational ingestion selects `all_buildings_power.csv` once. The other meter exports, transformers and presence indicators remain available as original source material. They are excluded from duplicate operational targets. Building mappings are Academic to acb, Boys_main plus Boys_backup to bh, Mess to db, Girls_main plus Girls_backup to gh, Library to lb, Lecture to lcb and Facilities to srb. Both hostel feeds must be observed before their total is accepted. The source README explicitly specifies watts and Unix timestamps with Asia/Kolkata display time. Power integration uses actual elapsed duration and a one-minute expected source interval. Forecast bins end every ten minutes.

The original weather file has separate airport and campus columns and a local-time unnamed index. Institute calendar dates are local dates and H/L activity is mapped to 1/0. Occupancy is the released occupancy_count proxy. Building-wise missingness and time coverage are recorded in `artifacts/reports/i-blend-audit.json`.

The original weather starts after the electrical release ends. User-authorized NOAA Global Hourly ISD files for station 42181099999, Indira Gandhi International Airport, supply historical weather for 2013–2017. Raw annual files remain under `data/raw/noaa_global_hourly`. `data/raw/i_blend/metadata/weather-extension-manifest.json` links them explicitly. Its hashes participate in dataset provenance. The original Figshare manifest remains the record of the original release.

NOAA DATE is UTC. TMP and DEW are tenths of degrees Celsius. Only quality flags 1 and 5 are accepted. Missing/suspect values remain missing. Duplicate reports prefer complete observations and then METAR FM-15. Relative humidity is calculated as 100 exp(17.67 Td/(243.5+Td) - 17.67 T/(243.5+T)) from valid observed temperature and dewpoint. This derived variable and the airport location must be declared in research reports. Historical observations are assumed available at their observation timestamp. Operational weather features use historical readings with bounded causal carry-forward.

NOAA provides the archive through its official Open Data Dissemination bucket. The station inventory and parsing rules are archived with the acquisition evidence. [NOAA access notice](https://www.nesdis.noaa.gov/news/service-location-change-integrated-surface-data-global-hourly), [ISD format specification](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf).
