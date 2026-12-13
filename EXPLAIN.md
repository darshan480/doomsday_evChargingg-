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

---

## Phase 5: Route, Risk, and Wait-Predictor Agents

### Real Output
Ran `python -m src.agents.route_agent` on **Mumbai** (`battery=12%`, `connector=CCS`, `hour=17`, `104` eligible stations in range; waits **SIMULATED**):
- **Fastest:** `#1 EVS04990` (7.66 km road, **44.7 min** total = 18.4m drive + 5.9m SIMULATED wait + 20.4m charge, $11.22, rel 36.0 High risk)
- **Cheapest:** `#1 EVS02170` (15.1 km road, **$3.40** at $0.10/kWh, 138.8m total, rel 20.0 High risk)
- **Greenest:** `#1 EVS04990` (Renewable energy, 44.7m total)
- **Most Reliable:** `#1 EVS00359` (17.89 km road, reliability **83.5/100 Low risk**, Monthly maint., built 2023)

### Plain-Words Explanation
We wired together three plain Python agent functions:
1. `wait_predictor.py`: loads our trained Random Forest to predict **SIMULATED** wait times for working, open stations in milliseconds.
2. `risk_agent.py`: computes the 0–100 reliability score (`40% age + 40% maintenance + 20% rating`) and assigns `Low` / `Medium` / `High` risk badges.
3. `route_agent.py`: filters stations that are working, open at the driver's hour, match the connector, and sit within battery range (`battery% × 3 km`), then ranks the top 3 in `Fastest`, `Cheapest`, `Greenest`, or `Most Reliable` mode with plain-English explanations.

### Likely Judge Questions & Answers
- **Q: Why does the Cheapest station (`EVS02170`) take 138.8 minutes total while Fastest (`EVS04990`) takes 44.7 minutes?**
  **A:** `EVS02170` is a 22 kW charger ($0.10/kWh -> 92.7 min to add 34 kWh), whereas `EVS04990` charges at our assumed 100 kW vehicle cap (20.4 min) for $11.22. Showing all three time components (`drive + SIMULATED wait + charge`) and cost lets drivers make an informed trade-off.
- **Q: How do you handle the 2,595 AC stations listed above 22 kW?**
  **A:** We keep the raw kW values unchanged and attach a transparent warning (`Note: dataset flags AC >22 kW`) in the station's reason whenever applicable.

---

## Phase 6: Streamlit Web App (Find a Charger, Emergency & About the Data)

### Real Output
- Emergency agent check (`run_emergency_comparison('Mumbai', 'blackout', seed=0)`):
  - `nearest`: **34.61%** stranded, `10.33` min avg wait, `18` failed stations (**SIMULATED**)
  - `bedrock`: **0.19%** stranded, `8.29` min avg wait, `18` failed stations (**SIMULATED**)
  - Reduction: **-34.42 pp** (~**928 drivers rescued** in this single blackout run).
- Streamlit headless server check (`streamlit run app.py --server.headless true --server.port 8502`):
  - `Uvicorn server started on :::8502`
  - `Streamlit HTTP Status: 200, Content Length: 7863` (zero errors).

### Plain-Words Explanation
We built the Streamlit multipage interface (`app.py` + `src/ui/views.py`) with interactive Folium maps:
- **Find a Charger:** lets a driver pick a city, click anywhere on the map (or use city centre), set battery %, connector, mode (`Fastest`, `Cheapest`, `Greenest`, `Most Reliable`), and hour, then displays the top 3 reachable stations with straight-line map connections, drive + SIMULATED wait + charge breakdown, cost, reliability badge, and plain-English reasons.
- **Emergency & Rerouting:** lets you pick any of the 5 disaster scenarios, report extra stations broken (`forced_failed_ids`), inspect failed stations in red on the map, and compare Nearest vs BEDROCK side by side.
- **About the Data:** shows all 4 EDA charts, the wait-model holdout metrics (`9.23 min MAE vs 15.74 min` guessing), and every `config.py` assumption.

### Likely Judge Questions & Answers
- **Q: Are the lines drawn on the Folium map actual driving routes?**
  **A:** No, and the app explicitly states so on the page. Because the dataset contains no road graph, map lines are straight-line connections and road distance is simulated as `straight_line × 1.3`.
- **Q: What happens when a user reports a station broken during an emergency?**
  **A:** That station ID is added to `forced_failed_ids` in `run_scenario`, marking it failed for both `nearest` and `bedrock` so both policies immediately reroute around the outage.

---

## Phase 7: Chatbot Orchestrator & Offline Fallback

### Real Output
Ran `python -m src.agents.orchestrator` (without `GEMINI_API_KEY`, verifying the offline keyword/regex fallback across English & Hindi):
- **English Route query** (`"Where can I charge fastest in Mumbai with 12% battery and CCS?"`) → `Route Agent` (`battery_pct=12.0, connector='CCS', mode='Fastest', hour=17`) → returned `EVS04990` (44.7m), `EVS01442` (50.9m), `EVS01917` (51.2m).
- **English Disaster query** (`"What happens in a blackout in Berlin and how does BEDROCK reroute?"`) → `Emergency Agent` (`city='Berlin', scenario='blackout'`) → `Nearest` 47.7% stranded vs `BEDROCK` 0.0% stranded (~1,161 drivers rescued, **SIMULATED**).
- **English Risk query** (`"Which stations in Toronto have high risk?"`) → `Risk Agent` (`city='Toronto'`) → 257 stations, mean reliability 52.2/100 (70 Low, 122 Medium, 65 High).
- **Hindi Route query** (`"मुंबई में 15% बैटरी पर सबसे सस्ता चार्जर कहाँ मिलेगा?"`) → `Route Agent` (`city='Mumbai', battery_pct=15.0, mode='Cheapest'`) → returned grounded Hindi response with `EVS03474` ($3.25), `EVS03505` ($3.25), `EVS03410` ($3.25).

### Plain-Words Explanation
We built `src/agents/orchestrator.py` and the **Chat Assistant** page in Streamlit. When a valid `GEMINI_API_KEY` is configured in `.env`, Gemini uses native function calling (`google-genai`) to choose one of five grounded tools (`Route Agent`, `Emergency Agent`, `Wait Predictor`, `Risk Agent`, `Planner Agent`) and explains only the numbers returned by those tools. When offline or missing a key/quota, a regex/keyword router extracts city, battery %, connector, mode, and scenario in English or Hindi and formats grounded answers directly, while displaying a live **Agent Trace Panel** showing which agent ran, its inputs, and why.

### Likely Judge Questions & Answers
- **Q: How do you prevent Gemini from hallucinating fake charging stations or wait times?**
  **A:** Gemini's system instruction forbids inventing numbers or station IDs and requires calling our Python tool functions. If Gemini responds without calling a tool, the orchestrator automatically falls back to a grounded tool call.
- **Q: Does the chatbot still work during a hackathon Wi-Fi outage or API quota limit?**
  **A:** Yes—any missing key, network error, or quota error triggers the deterministic keyword/regex fallback across both English and Hindi, and logs the exact fallback reason in the UI trace panel.

---

## Phase 8: Infrastructure Planner Agent & Streamlit Page

### Real Output
Ran `python -m src.agents.planner_agent` on **Mumbai** (`combined` scenario, `k_new=5`, `seed=0`, **SIMULATED**):
- **Top 5 Critical Stations (Doom Score = extra stranded drivers if removed):**
  1. `EVS00620` (+23 extra stranded, 10 spots, Medium risk)
  2. `EVS04987` (+22 extra stranded, 10 spots, Medium risk)
  3. `EVS02577` (+21 extra stranded, 9 spots, High risk)
  4. `EVS00495` (+19 extra stranded, 10 spots, High risk)
  5. `EVS00759` (+18 extra stranded, 8 spots, Medium risk)
- **KMeans New Sites (clustered on BEDROCK unserved drivers):**
  - `NEW-MUM-01` through `NEW-MUM-05` (clusters of 83 to 227 unserved drivers each; 8 spots, 150 kW each).
- **Measured Re-Simulation Improvement:**
  - `Nearest`: **60.75% → 59.31%** stranded (**-1.44 pp**, **58** extra drivers served)
  - `BEDROCK`: **18.45% → 16.23%** stranded (**-2.22 pp**, **90** extra drivers served — 100% of the 90 usable slots added across the 5 new 8-spot sites!)

### Plain-Words Explanation
We added `src/agents/planner_agent.py` and the **Infrastructure Planner** page. First, it measures each high-load station's "doom score" (how many additional drivers get stranded if that single station fails). Next, it runs KMeans clustering on the coordinates of stranded drivers to place `k` new charging hubs right where demand gaps occur. Finally, it re-runs the exact same disaster seed with those new sites added (without altering the base city's failure or driver RNG stream) so planners see the measured drop in stranding.

### Likely Judge Questions & Answers
- **Q: How did you make sure adding new stations didn't accidentally change the disaster or driver locations in the re-simulation?**
  **A:** In `src/sim/simulator.py`, initial station failures and driver draws are generated strictly from `base_stations_df` first using the seed, and `extra_stations_df` (with `Usage Stats = 0`) is appended afterward so before/after comparisons face the exact same disaster and drivers.
- **Q: Why does BEDROCK rescue 90 drivers from 5 new 8-spot stations while Nearest rescues 58?**
  **A:** Five 8-spot stations provide `5 × 18 = 90` slots within the 60-minute wait limit. BEDROCK routes drivers to fill 100% of those 90 slots, whereas Nearest leaves drivers to overload nearby legacy stations or miss the new hubs.

---

## Phase 9: Pitch Materials, Demo Script, Judge Q&A & Final README

### Real Output
Created and verified all hackathon presentation & documentation files:
- `docs/PITCH_SLIDES.md` (8-slide pitch deck outline grounded in measured numbers)
- `docs/DEMO_SCRIPT_3MIN.md` (timed 3-minute live Streamlit demo walkthrough)
- `docs/JUDGE_QA.md` (10 anticipated judge questions with concise technical answers)
- `README.md` (complete architecture, verified Mumbai & ML metrics, and setup/run commands)

### Plain-Words Explanation
We packaged everything needed for the hackathon presentation—a crisp 8-slide outline, a step-by-step 3-minute demo script, 10 tough judge Q&As, and a clear README so anyone can set up `.venv`, optionally add a Gemini key in `.env`, and run the 5-page Streamlit app.

### Likely Judge Questions & Answers
- **Q: What happens if time or Wi-Fi fails during the live demo?**
  **A:** All 5 pages run 100% locally with precomputed EDA charts and our saved Random Forest model (`wait_rf_model.joblib`), and the Chat Assistant switches seamlessly to its English/Hindi keyword & regex fallback with zero internet or API quota required.
