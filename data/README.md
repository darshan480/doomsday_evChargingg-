# EV PULSE AI data directory

- `detailed_ev_charging_stations.csv`: repository-provided static, synthetic/demo-oriented station metadata; original values are preserved.
- `cleaned_ev_charging_stations.csv` and `city_ev_charging_stations.csv`: derived files from the existing EDA pipeline.
- `processed/`: derived, flagged station metadata and the Mumbai-labelled demo subset.
- `sim_wait_training.csv`: simulator-generated training rows; not observed charging sessions.
- `phase2/`: separate Phase 2 validated export with diagnostic flags; no source rows removed.
- `reports/`: the existing dataset audit plus Phase 2 inventory and quality reports.

See [data source notes](../docs/data_sources.md), [Phase 2 EDA report](../docs/phase2_eda_report.md), and [prediction limitations](../docs/phase2_data_limitations.md) before using these files. No repository CSV currently contains a charging session timeline or live charger status.
