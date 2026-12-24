# Post-migration dataset report

**The recomputed I-BLEND fingerprint is `4b9a1a29f0c21ef6`.** It matches the prior fingerprint. The source of record is `data/raw/i_blend` with sibling `data/raw/noaa_global_hourly`. Local acquisition metadata records the I-BLEND collection DOI `10.6084/m9.figshare.c.3893581`, collection 3893581, and complete status. The DECODE publication DOI in the project brief is `10.1016/j.enbuild.2024.113950`.

| Check | Current result |
| --- | --- |
| Raw files | 67, including 9 outside the manifest checks: two placeholders, two acquisition manifests, four article records and one collection record. |
| Manifest SHA-256 and byte sizes | 58 of 58 matched, covering 2,303,003,589 bytes. Four archives, 48 extracted files, five NOAA station-year CSVs and the NOAA station inventory. |
| Original dataset archives | 7-Zip test exit 0 for all four. Weather 47,862 B, occupancy 4,364,867 B, energy 589,226,996 B and calendar 8,206 B. |
| Extracted file CRC and size | All 48 passed against ZIP central directories. Weather 5, occupancy 11, energy 20, calendar 12. Directory entries omitted. |
| Application discovery equivalent | 19 recognised, with 1 energy, 7 occupancy, 6 weather, 5 calendar. 22 unknown candidates, including metadata and redundant/discovery-excluded released feeds. |
| Processed cache | 14 main CSVs and 13 preflight CSV copies matched their sidecar SHA-256 and the source fingerprint. No orphan CSVs in these cache folders. |

The energy aggregate CSV header covers Academic, Boys Hostel mains/backup, Mess, Girls Hostel mains/backup, Library, Lecture and Facilities. The seven corresponding building keys are acb, bh, db, gh, lb, lcb and srb, each with a released occupancy CSV. Hostel totals require both meters. Weather is the released campus/airport comparison file plus five 2013–2017 NOAA Global Hourly files from Indira Gandhi International, USAF 421810 / WBAN 99999 (VIDP). The extension documents UTC timestamps, temperature/dewpoint quality flags 1 and 5, and relative humidity derived from observed temperature and dewpoint. Calendar includes 2013–2017, with partial 2013 coverage recorded historically. Source presence does not guarantee uninterrupted usable coverage. The existing coverage and denominator reports describe time gaps and eligibility. [Dataset quality](../DATASET_QUALITY_REPORT.md) · [Coverage table](../dataset_coverage.csv)

## Relocation and reproduction

An independent local check mapped official extracted members using modality, file ID and member name, and NOAA CSVs through the sibling directory using year and station filename. It reproduced `discover_files` ordering and `source_provenance` identity serialization. It used the locally recomputed sizes and hashes with acquisition paths as stable identity keys, then took the first 16 hex characters of the SHA-256 over the sorted-key JSON array. All recognised files matched the acquisition records, so the verified combined I-BLEND/NOAA origin is supported by the transferred local evidence. The app's Python entry point awaits interpreter recovery.

`data/loader.py` prefers a valid local NOAA sibling path and has a recorded-path fallback. `data/provenance.py` matches relocated official extracted members, preserving their old strings as acquisition identity after hash verification. The stored operational SQLite dataset path is independent of that fallback. Preserve manifest paths for historical identity and use the current root for new registrations or disposable fixtures. No data acquisition or external verification was needed. [Prior integrity details](../DATASET_INTEGRITY_REPORT.json) · [Integrity report](POST_MIGRATION_INTEGRITY_REPORT.md)
