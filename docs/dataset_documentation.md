# EVORA Dataset Documentation

- **Source file:** `data/detailed_ev_charging_stations.csv` (5,000 rows, 17 columns, 0 missing values, 0 duplicate rows, 0 duplicate `Station ID`s).
- **Important disclaimer:** The dataset is synthetic/demonstration-oriented. It has **no** timestamps, session queue logs, live availability status, operator payment endpoints, or road-graph edges.
- **Validation flags added in `data/processed/stations_cleaned.csv` (original columns untouched):**
  - `flag_synthetic_random_city`: `True` for 500 `"Random Rd, City N"` rows with random global coordinates. Retained in full dataset view with warning; excluded from city-specific hubs.
  - `flag_geo_outlier`: `True` if a city-labelled station sits >25 km from its city's median coordinate (0 rows in validated 4,500 city records).
  - `flag_ac_above_22kw`: `True` for 2,595 `AC` rows listing `Charging Capacity (kW) > 22` (50/150/350 kW). Flagged transparently, never modified.
  - `flag_dc_low_kw`: `True` for `DC Fast Charger` rows listing `<= 22 kW`.
  - `is_verified_live_status`: `False` across all rows because no live telemetry feed is attached.
- **Mumbai Demo Subset (`data/processed/mumbai_demo_stations.csv`):** 315 validated Mumbai-labelled stations used for rapid city demonstration. Street addresses in synthetic benchmarks are treated as demonstration labels, not verified physical storefronts.
