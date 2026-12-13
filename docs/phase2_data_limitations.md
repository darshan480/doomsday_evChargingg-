# Phase 2 Data Limitations and Prediction Readiness

## What current data supports

- Static descriptive analysis of the packaged station table's own fields.
- Demonstration maps and city-labelled scenario experiments, with the explicit warning that the packaged records are synthetic/demo-oriented and not independently verified locations.
- Reproducible tests of the existing simulator and the model trained against that simulator.
- Heuristic station ranking from supplied metadata fields, provided listed price, connector, capacity, and open-hours values are shown as unverified dataset values.

## What current data does not support

- Time-based real demand forecasting: no observation timestamps, session arrivals, or historical station-level demand series exist.
- Real queue or waiting-time estimation: no queue observations, occupancy history, charger live status, arrival/service events, or measured sessions exist.
- Training/validation against observed kWh, charge duration, or charging events: none of those are in the current station metadata.
- Verified station location, connector compatibility, current price, or operational status claims. The raw table has plausible-looking city labels but no recorded source provenance; 500 records explicitly match `Random Rd, City N`, and capacity/class labels have extensive suspicious combinations.

## Demand forecast vs queue estimate

A **demand forecast** predicts arrivals or energy requested over a future time interval, using historical timestamped demand and relevant calendar/context features. A **queue estimate** needs arrival rates plus service/charging-duration and current queue/occupancy/capacity state. Historical session data may support arrival and session-duration models, but a live queue estimate additionally requires timely station telemetry and reliable station/connector mapping. Do not describe the current simulation-trained wait model as a real-world predictor.

## Recommended Phase 3 research path

1. Obtain authorized ACN-Data credentials or an official file export, retain the downloaded source unchanged, record access date/site/field schema and cite the dataset.
2. Build a separate session-data staging area; normalize connection/disconnection timestamps to UTC and retain site timezone. Flag invalid timestamps, nonpositive durations, missing station IDs, and negative/missing energy rather than silently dropping records.
3. Begin with descriptive arrivals and a simple seasonal baseline. Use chronological splits by time, avoid random row splits, and report per-site metrics. Separate Caltech/JPL/Office 1 site evaluation and label geography/workplace domain shift.
4. Compare MAE/RMSE/WAPE only where denominator behavior is defined, against persistence/seasonal-naive baselines. Do not use the static metadata usage column as an observed target.
5. Keep queue modeling as a later distinct task; require live occupancy/connector/port status and measured arrivals/service times before claiming live wait predictions. Until then use clearly labeled scenario simulation only.
