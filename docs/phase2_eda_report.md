# Phase 2 Exploratory Data Analysis

Generated from repository data with `python -m backend.ml.preprocessing.data_foundation`. The raw station file is read only; a separate all-rows diagnostic export and JSON reports are written under `data/phase2/` and `data/reports/`.

## Findings

- The raw station table has **5,000 rows and 17 columns** with zero missing cells, exact duplicate rows, or duplicate station IDs. All coordinates pass numeric range checks, but range validity does not verify that a point is a real charging site.
- **500 rows** match the explicit `Random Rd, City N` address pattern and use global random-looking coordinates. The other 4,500 rows have plausible city labels, but no source/citation or site identifiers establish that their station names, addresses, and points are real.
- Capacity values are limited to **22, 50, 150, and 350 kW**. Charger class and capacity combinations look suspicious: **2,595 AC-labeled rows exceed 22 kW**, and **398 DC Fast rows are at or below 22 kW**. Flags preserve these records; do not interpret these as validated hardware facts.
- The generic `Type 2` connector label is also checked against a conservative 43 kW AC ceiling; rows above it are flagged for investigation. Connector variants are not specified in the source, so this is a plausibility warning, not a definitive incompatibility verdict.
- Listed prices span **$0.10–$0.50/kWh** and have no source or tariff timestamp. Availability is only three static labels (`24/7`, `6:00-22:00`, `9:00-18:00`), not live station status. `Usage Stats (avg users/day)` spans 10–100 and prior EDA reported near-uniform values and poor metadata-only predictability.
- No current repository CSV has a timestamp/date field. There are no session records, delivered-energy values, charging durations, observed arrivals, or hour/day profiles. Consequently, session arrivals by hour, energy/session, duration, and weekday/weekend charts were not generated.
- `data/sim_wait_training.csv` has **60,697 rows and 14 columns** and includes `city`, `scenario`, `arrival_share`, and `target_wait_min`; it is derived from seeded simulator outputs, not observed sessions. The existing wait model is valid only as a simulation-model experiment, not a real-world queue predictor.
- The root, `data/`, and ignored `(1)` raw station files are byte-identical copies, so they are one dataset, not three independent samples.

## Charts generated

All chart filenames and quality counts are recorded in `data/reports/phase2_data_quality.json`.

1. Rows by address city label (labels explicitly caveated).
2. Charger type distribution.
3. Listed capacity values.
4. Listed prices.
5. Claimed daily usage values.
6. Availability labels.
7. Connector labels (multi-connector rows can count in multiple categories).
8. Global coordinate scatter (not a basemap and not location verification).
9. Overlapping validation-flag counts.

No session-derived chart was made because the fields are absent. The JSON audit captures column types, nulls, duplicate counts, categorical distributions, value ranges, SHA-256, source classification, and flags.

## Prediction readiness

Static station metadata can support cautious descriptive summaries and explicitly simulated demonstrations. It cannot support a genuine temporal demand forecast, measured waiting-time model, or real queue estimate. Demand forecasting requires timestamped session/arrival or energy time series. Queue estimation additionally requires service duration and current occupancy/availability telemetry. See [Phase 2 limitations](phase2_data_limitations.md) and [source notes](data_sources.md).
