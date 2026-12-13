# BEDROCK — Hackathon Pitch Slide Outline (TRIGON 2.0: DOOMSDAY)

## Slide 1: Title — BEDROCK: EV Charging Demand & Disaster Routing Agent
- **Tagline:** Keeping EVs moving when the grid breaks.
- **Problem:** When blackouts or evacuations hit, drivers blindly flock to the nearest charger—causing massive queues, wasted battery, and stranded vehicles.
- **Three Pillars:** (1) Tell a driver **WHERE TO CHARGE**, (2) show **WHAT HAPPENS IN A DISASTER** and how to reroute, and (3) tell a planner **WHERE TO BUILD**.

## Slide 2: Data Reality Check & Integrity
- Dataset: `detailed_ev_charging_stations.csv` (5,000 rows, 17 columns, 0 missing values).
- **3 Critical Findings from EDA:**
  1. **500 synthetic rows excluded:** `"Random Rd, City N"` with random global coordinates → isolated `4,500` real-city stations across **15 cities** (`257–324` each).
  2. **2,595 AC > 22 kW anomalies flagged** (out of 3,402 AC rows) — flagged transparently, never silently altered.
  3. **Usage Stats is uniform noise (`10–100`):** 5-fold Random Forest R² = **-0.0162** → we did *not* fake a usage predictor.
- **Honest Limitations:** No timestamps, session waits, outages, or road networks → every dynamic quantity is explicitly labeled **SIMULATED** and controlled in `config.py`.

## Slide 3: Disaster Simulator (5 Scenarios, Seed-Deterministic)
- **Assumptions (`config.py`):** 15% of daily usage in a 120-min rush window (`17:00`), battery 3–30%, range = `battery% × 3 km`, road factor `× 1.3`, 45-min sessions, stranded if wait > 60 min or out of range.
- **5 Scenarios:** `normal`, `blackout` (5 km radius outage), `random_failure` (maintenance × age penalty), `evacuation` (6 km shift + 1.5× demand), `combined`.
- **Fair Comparison:** Failures depend *only* on the random seed, never on the routing policy.

## Slide 4: BEDROCK Policy vs Nearest Baseline (Mumbai, 20 Seeds, SIMULATED)
- **Nearest (Baseline):** Drivers go to closest open charger ignoring queues.
- **BEDROCK (`observe → decide → act`):** SciPy `linear_sum_assignment` across valid slots (`wait ≤ 60 min`), minimizing `travel + wait` with low-battery priority waves.
- **Measured Results (Mumbai, 20 seeds, SIMULATED):**
  - `normal`: **30.2% → 0.1%** stranded (**-30.1 pp**)
  - `blackout`: **35.2% → 0.1%** stranded (**-35.0 pp**)
  - `random_failure`: **32.9% → 0.1%** stranded (**-32.8 pp**)
  - `evacuation`: **49.3% → 4.0%** stranded (**-45.4 pp**)
  - `combined`: **54.7% → 21.6%** stranded (**-33.1 pp**)

## Slide 5: ML Wait Predictor (Simulation Surrogate)
- Trained `RandomForestRegressor` on `48,974` working-station rows across 12 cities (`15 cities × 5 scenarios × 3 seeds`, `ARRIVAL_SHARE` 0.05–0.20).
- **Strict City Holdout (Mumbai, Berlin, Toronto — 11,723 unseen rows):**
  - **MAE: 9.23 min** vs **15.74 min** mean-guess baseline (**R² = 0.4927**).
- *Explicitly labeled:* Learns our **SIMULATION**, not real-world telemetry.

## Slide 6: Multi-Agent Architecture & Chatbot (English + Hindi)
- **6 Plain-Python Agents:** Orchestrator (`Gemini function calling + offline regex fallback`), Route Agent (`Fastest / Cheapest / Greenest / Most Reliable`), Wait Predictor, Risk Agent (`Low/Medium/High` badge), Emergency Agent, Planner Agent.
- **Zero Hallucinations:** Gemini only picks tools and explains returned numbers; live **Agent Trace** panel shows which agent ran, with what inputs, and why.

## Slide 7: Infrastructure Planner & Measured Impact
- **Doom Score:** Single-station removal impact (e.g., `EVS00620` removal strands **+23** extra drivers in Mumbai `combined`).
- **KMeans Siting + Re-simulation:** Clustering unserved drivers to place 5 new 8-spot stations cuts `combined` stranding from **18.45% → 16.23%** under BEDROCK (**90 extra drivers served** = 100% slot utilization).

## Slide 8: Limitations & Next Steps
- Map lines are straight lines (`× 1.3` detour factor), not real OSRM/Google Maps routing.
- Plug in real OCPP live charger status, smart-meter telemetry, and road-graph travel times without changing the agent interfaces.
