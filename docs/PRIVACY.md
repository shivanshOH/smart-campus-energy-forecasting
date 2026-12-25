# Privacy-aware data policy

This project is **privacy-aware**. It does not claim formal privacy preservation: differential privacy is not implemented and no anonymity guarantee is made.

## What is used

- Occupancy is an estimate of the people in each building every 10 minutes, from the published I-BLEND dataset. It was derived from aggregated Wi-Fi records, so it is not an exact head count: a person without a connected device is missed and one with several may be counted more than once. The input files contain a timestamp and a count, with no names, device identifiers or movement records.
- Forecasting uses one total per building. Nothing in the project tries to identify or follow a person.

## Remaining risk

Estimated counts of 1 to 4 people make up about 50% of readings in the facilities building, 46% in the lecture building and 16% in the library. Combined with outside knowledge, such as who has keys, a small count could suggest that a particular person was present. Building totals alone do not remove this risk.

## Rules

1. **Purpose:** use occupancy for energy forecasting research only, never for attendance, discipline or monitoring people.
2. **Detail:** do not add data finer than building level and 10 minutes, or any personal identifier.
3. **Sharing:** report errors and averages. If occupancy values must be shown publicly, group counts below 5 as "fewer than 5".
4. **Storage:** raw data, databases and per-row study predictions stay on the research computer and out of Git.
5. **Access:** the dashboard has no login, so it runs on this computer only. Add authentication before putting it on a network.
6. **Retention:** delete raw and derived occupancy files when the project and its assessment are complete, unless the institute requires otherwise.
7. **Live use:** using real campus counts instead of the published dataset needs institute approval, notice to occupants and a new review.

## Value against cost

Occupancy should be collected only if it earns its place. If the study finds no reliable improvement in forecasts, the privacy-aware recommendation is not to collect it for this purpose.
