# Energy clock correction

Found 25 December 2026 while rehearsing the study on validation data.

## Fault

In the released `all_buildings_power.csv`, energy timestamps run **4.5 hours early** from the weekend of 8-9 July 2017. The dataset README says all timestamps convert with Asia/Kolkata and does not mention this. The approved study period, 25 July to 22 October 2017, lies entirely inside the fault.

## Evidence

- **Same season, one year apart:** minutes to add so that 25 July-25 September 2017 weekday profiles match 2016.

| Meter | Minutes | Correlation after shift |
|---|---:|---:|
| Academic | 275 | 0.997 |
| Lecture | 274 | 0.997 |
| Library | 273 | 0.994 |
| Facilities | 269 | 0.993 |
| Boys hostel mains | 266 | 0.986 |
| Girls hostel mains | 276 | 0.976 |
| Dining | 247 | 0.990 |

- **Controls:** the same test gives -25 to +12 minutes for August-September 2015, and -19 to +6 for April-June 2017 where data allow.
- **Onset:** daily Academic profiles need about 0 minutes through Friday 7 July and about 267 from Monday 10 July.
- **Occupancy is not shifted.** It still rises around 08:00-09:00, while recorded lecture building power started at about 03:30.
- **Likely cause:** 270 minutes is the difference between India and UK summer time. Lecture building start times move again around 30 October, just after UK clocks changed on 29 October. The cause is an inference; the offset is measured.

## Correction

- Recorded 10 July to 28 October 2017: add 270 minutes.
- Recorded 8-9 July 2017: dropped, because the exact changeover is unknown.
- Recorded from 29 October 2017: dropped, because the new offset is not established.
- Raw files are unchanged. The rule is in `src/campus_forecast/data/clock.py`.

## Effect on earlier results

- The September 2016 pilot and matched C/E/F results are unaffected.
- The October 2017 academic building transfer check paired occupancy with the wrong hours. Its occupancy result (E) should not be used.
- The first run of the two-stage study used the faulty clock. It is kept in `docs/evidence/study-uncorrected-clock` for the record and is superseded.

## Exposure of the test period

Daily load patterns for the whole period, including 9-22 October, were viewed to diagnose the fault. The 270-minute value is supported by the training dates alone. No model had been scored on the study's test rows.
