# EV Charging Demand & Routing Agent (BEDROCK) — Plain-Language Guide & Judge Q&A

This document records the real outputs, plain-words explanations, and likely hackathon judge questions + answers after each build phase.

---

## Phase 0: Project Skeleton, Assumptions Config, and Dependencies

### Real Output
- Virtual environment `.venv` created and dependencies installed (`pandas`, `numpy`, `scipy`, `scikit-learn==1.8.0`, `streamlit`, `folium`, `streamlit-folium`, `matplotlib`, `seaborn`, `joblib`, `python-dotenv`, `google-genai`).
- Import verification command output:
  `Phase 0 imports OK! sklearn = 1.8.0 RAW_CSV_PATH = detailed_ev_charging_stations.csv exists = True`
- Core files created/connected:
  - `config.py` (merged repository disaster/cascade assumptions with paths, routing, ML, and `.env` Gemini settings)
  - `.gitignore` (excludes `.env`, `.venv/`, `__pycache__/`, `*.joblib`, `*.pkl`, and duplicate local CSV)
  - `.env.example` (template for `GEMINI_API_KEY` and `GEMINI_MODEL`)
  - `requirements.txt`, `src/__init__.py`, `src/agents/__init__.py`, `src/sim/__init__.py`, `src/ml/__init__.py`, `src/data/__init__.py`

### Plain-Words Explanation
We set up the clean project folder structure and put every single assumption (how many drivers arrive, battery %, road detour factor, blackout radius, cascade threshold, charging speed cap) into one file, `config.py`, with explicit `SIMULATED` comments. We never touch or edit the original `detailed_ev_charging_stations.csv`, and we put secrets like `.env` in `.gitignore` so API keys never leak to the public GitHub repository.

### Likely Judge Questions & Answers
- **Q: Why keep all assumptions in `config.py` instead of hardcoding them inside functions?**
  **A:** Because our dataset has no live wait times, road speeds, or outage logs. Centralizing every simulated assumption in `config.py` makes the simulation transparent, auditable, and easy to sensitivity-test (for example, changing `ARRIVAL_SHARE` from `0.15` to `0.10` or `0.05`) without touching model or agent logic.
- **Q: How do you protect API keys on a public repo?**
  **A:** `.env` is listed in `.gitignore`, only `.env.example` with a placeholder is committed, and the chatbot also has a full offline keyword/regex fallback if no API key is present.

---

## Phase 1: Exploratory Data Analysis (EDA) & Data Cleaning

### Real Output
Ran `python -m src.data.eda` on `detailed_ev_charging_stations.csv` (original file untouched):
- **Dataset shape & completeness:** 5,000 rows, 17 columns, 0 missing values.
- **Synthetic ("Random Rd") rows:** 500 rows with `"Random Rd, City N"` addresses and random global coordinates -> flagged `is_fake_city=True` and excluded from `data/city_ev_charging_stations.csv`.
- **Real city rows:** 4,500 rows across 15 cities (`257` to `324` stations per city).
- **Distance from city centre:**
  - Straight-line distance from each city's mean station lat/lon: city medians range from **6.66 km to 11.00 km**, max **18.86 km**.
  - CSV column `Distance to City (km)`: city medians range from **9.16 km to 10.79 km**, max **20.00 km**.
- **Availability counts:** `24/7` (1,681), `6:00-22:00` (1,673), `9:00-18:00` (1,646).
- **Charging capacity levels (kW):** `[22, 50, 150, 350]`.
- **AC vs kW anomaly:** **2,595** of 3,402 `AC` rows have `Charging Capacity (kW) > 22` -> flagged with `ac_high_kw_flag=True` (not modified).
- **Usage Stats unpredictability:** Values span **10 to 100** (mean `55.02`, std `26.27`, nearly uniform). 5-fold Random Forest cross-validation R² scores predicting `Usage Stats (avg users/day)` from all other columns: `[-0.0141, -0.0167, -0.0419, -0.0091, 0.001]` (mean **-0.0162**).
- **Outputs written:** `data/cleaned_ev_charging_stations.csv` (5,000 rows with flags), `data/city_ev_charging_stations.csv` (4,500 real-city rows), `artifacts/eda_summary.json`, and 4 charts in `artifacts/charts/`.

### Plain-Words Explanation
We inspected the 5,000-row dataset without changing the raw CSV. Every verified fact checked out: 500 rows are fake synthetic addresses, 4,500 rows sit in 15 real cities, 2,595 "AC" chargers paradoxically list >22 kW (which we flag instead of altering), and daily Usage Stats is basically random uniform noise between 10 and 100 (`R² ≈ -0.016`), so building a model to predict usage from station metadata would be meaningless. Because the dataset has no timestamps, session logs, outages, or road networks, we cleanly separate real station facts from our **SIMULATED** demand and wait-time modeling.

### Likely Judge Questions & Answers
- **Q: Why did you exclude 500 rows instead of keeping all 5,000?**
  **A:** Those 500 rows have synthetic addresses (`"Random Rd, City N"`) and coordinates scattered randomly across oceans and continents, so including them in city-level demand or spatial routing would corrupt real-city centers and distances.
- **Q: Why didn't you fix the 2,595 AC chargers with >22 kW capacity?**
  **A:** In synthetic/scraped benchmark data, altering raw labels without ground truth introduces silent bias. We flag them (`ac_high_kw_flag`) so users and judges see the data quirk transparently while preserving the original dataset integrity.
- **Q: Why not train an ML model to predict Usage Stats?**
  **A:** We tested a 5-fold Random Forest regressor and got mean R² = `-0.0162` (worse than predicting the mean), proving Usage Stats is independent uniform noise (`10-100`). So we use Usage Stats as an input demand weight in the simulator rather than pretending to predict it.

---

## Phase 2: Disaster Simulator & Nearest Baseline

### Real Output
Ran `python -m src.sim.simulator` on **Mumbai** across **20 seeds (0–19)** (all values **SIMULATED**):

| Scenario | Mean Stranded % | Mean Avg Wait (min) | Mean P95 Wait (min) | Mean Failed Stations | Cascade Rounds |
|---|---:|---:|---:|---:|---:|
| `normal` | 30.2% | 10.1 | 45.0 | 0.0 | 0.00 |
| `blackout` | 35.2% | 10.5 | 45.5 | 28.9 | 0.00 |
| `random_failure` | 32.9% | 10.6 | 45.0 | 31.9 | 0.00 |
| `evacuation` | 49.3% | 12.1 | 51.1 | 0.0 | 0.00 |
| `combined` | 54.7% | 12.7 | 51.8 | 57.6 | 0.00 |

Sensitivity to `ARRIVAL_SHARE` on Mumbai `normal` (20 seeds, **SIMULATED**):
- `ARRIVAL_SHARE = 0.05` -> **10.2%** stranded
- `ARRIVAL_SHARE = 0.10` -> **21.4%** stranded
- `ARRIVAL_SHARE = 0.15` -> **30.2%** stranded

### Plain-Words Explanation
We built `run_scenario(city, scenario, policy, seed, params, return_details)` in `src/sim/simulator.py`. For each city, it generates a rush-hour wave of EV drivers (15% of daily station usage, battery 3%–30%) and simulates five disaster scenarios where station failures depend only on the random seed—never on the routing policy. In the `nearest` baseline, every driver blindly heads to the closest working, open charger within range. Because nearby drivers pile onto popular stations while nearby stations sit empty, ~30.2% of drivers get stranded even on a normal evening, rising to 54.7% under combined blackout + random failures + evacuation.

### Likely Judge Questions & Answers
- **Q: How closely does your baseline match the expected reference numbers?**
  **A:** Across 20 seeds in Mumbai, our simulated stranded rates match closely: `normal` 30.2% (ref 30.1%), `blackout` 35.2% (ref 34.5%), `random_failure` 32.9% (ref 32.8%), `evacuation` 49.3% (ref 48.6%), and `combined` 54.7% (ref 55.8%). Sensitivity to `ARRIVAL_SHARE` also matches: 10.2% at 0.05 (ref 10.6%) and 21.4% at 0.10 (ref 20.9%).
- **Q: Why did you disable permanent overload station-tripping (`ENABLE_OVERLOAD_CASCADE = False`) by default?**
  **A:** Testing revealed that permanently shutting down every station whose arrivals exceed `1.2 x slots` causes 224/315 Mumbai stations to trip on a normal day (jumping normal stranded % to 66.8%). Instead, turned-away drivers (`wait > 60 min`) are counted as stranded, matching the baseline reference, while overload cascading remains an optional stress-test toggle in `config.py`.

---

## Phase 3: BEDROCK Capacity-Aware Assignment Policy

### Real Output
Ran `python -m src.agents.bedrock` comparing `nearest` vs `bedrock` on **Mumbai** across **20 seeds (0–19)** per scenario (all values **SIMULATED**, 200 simulation runs in 22.1s):

| Scenario | `nearest` Stranded | `bedrock` Stranded | Reduction | `nearest` Avg / P95 Wait | `bedrock` Avg / P95 Wait |
|---|---:|---:|---:|---:|---:|
| `normal` | 30.2% | **0.1%** | **-30.1 pp** | 10.1m / 45.0m | **6.8m / 30.0m** |
| `blackout` | 35.2% | **0.1%** | **-35.0 pp** | 10.5m / 45.5m | **9.5m / 38.4m** |
| `random_failure` | 32.9% | **0.1%** | **-32.8 pp** | 10.6m / 45.0m | **9.6m / 37.8m** |
| `evacuation` | 49.3% | **4.0%** | **-45.4 pp** | 12.1m / 51.1m | **18.3m / 56.2m** |
| `combined` | 54.7% | **21.6%** | **-33.1 pp** | 12.7m / 51.8m | **18.3m / 56.2m** |

### Plain-Words Explanation
We implemented the `bedrock` agent in `src/agents/bedrock.py` following an **observe → decide → act** architecture. Instead of letting drivers pile onto the closest charger until queues overflow, `bedrock` inspects all open working slots with wait ≤ 60 min, prioritizes low-battery drivers first (lowest % battery routed in earlier waves), and solves optimal slot matching via SciPy's `linear_sum_assignment` minimizing `travel_time + wait`. Under normal, blackout, and random-failure conditions, stranding drops from ~30–35% down to **0.1%** (only drivers whose initial battery cannot reach any working charger). Even in mass evacuation (`4,043` drivers for `3,883` slots), BEDROCK utilizes virtually 100% of remaining city slots (`4.0%` stranded vs `49.3%` baseline).

### Likely Judge Questions & Answers
- **Q: Why does `bedrock` have a slightly higher average wait in `evacuation` (18.3m vs 12.1m) even though it strands far fewer people?**
  **A:** Because `nearest` turns away nearly half the drivers (`49.3%`), so its average wait only measures the lucky nearby cars. `bedrock` rescues an extra 45% of drivers by routing them to second- and third-tier slots with 20–50 min waits rather than stranding them.
- **Q: How do you guarantee low-battery drivers don't get crowded out by high-battery drivers?**
  **A:** `decide()` sorts eligible drivers by battery % ascending and runs `linear_sum_assignment` in priority waves (`PRIORITY_WAVE_SIZE = 700`), ensuring 3%–10% battery drivers claim reachable slots before high-battery drivers who have the range to drive further.

---

## Phase 4: ML Wait-Time Predictor (`RandomForestRegressor`)

### Real Output
Ran `python -m src.ml.wait_model` (15 cities × 5 scenarios × 3 seeds, `ARRIVAL_SHARE` random in `0.05–0.20`):
- **Dataset split:** `48,974` training rows (12 cities) | `11,723` unseen test rows (held out: **Mumbai, Berlin, Toronto**).
- **Test MAE (unseen cities):** **9.23 min** vs Baseline Mean-Guess MAE **15.74 min** (a 41% error reduction).
- **Test R² (unseen cities):** **0.4927**
- **Top feature importances:** `spots` (0.2204), `slots` (0.2127), `dist_nearest_station_km` (0.1349), `dist_centre_km` (0.1299), `city_demand` (0.1292).
- **Saved artifacts:** `data/sim_wait_training.csv`, `artifacts/wait_rf_model.joblib`, `artifacts/wait_model_metrics.json`.
- **Important limitation:** *It learns our SIMULATION (`nearest` routing waits), NOT real-world observed queue timestamps.*

### Plain-Words Explanation
Running the full city simulator every time a single driver asks "how long is the wait?" would be too slow. So we ran the simulator across 15 cities and 5 scenarios to generate 60,697 working-station examples, then trained a Random Forest using only features knowable **before** running a simulation (station spots/slots, kW, distance to city centre, nearest working neighbor distance, working stations/spots within 2 km, city demand, city working spots). Testing on three completely unseen cities (Mumbai, Berlin, Toronto), the model achieves **9.23 min MAE** vs **15.74 min** for guessing the average (`R² = 0.4927`).

### Likely Judge Questions & Answers
- **Q: Why hold out 3 entire cities (Mumbai, Berlin, Toronto) instead of a random row split?**
  **A:** A random row split would leak the same city's station geometry across train and test. Holding out entire cities tests true spatial generalization to cities the model has never seen.
- **Q: Does this predict real-world EV wait times?**
  **A:** No—and we state that explicitly everywhere. Because the raw dataset has no timestamps, session logs, or live queues, this model learns the dynamics of our **SIMULATED** rush-hour demand and nearest-charger queuing.
