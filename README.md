# BEDROCK — EV Charging Demand & Disaster Routing Agent

Built for the **TRIGON 2.0 Doomsday Data Hackathon**.  
BEDROCK is a multi-agent EV charging platform and Streamlit web app that:
1. Tells a driver **WHERE TO CHARGE** (top 3 reachable stations across `Fastest`, `Cheapest`, `Greenest`, and `Most Reliable` modes).
2. Shows **WHAT HAPPENS IN A DISASTER** (`normal`, `blackout`, `random_failure`, `evacuation`, `combined`) and compares naive `nearest` routing vs **BEDROCK** (`observe → decide → act` capacity-aware optimization via SciPy `linear_sum_assignment`).
3. Tells a planner **WHERE TO BUILD** (station criticality "doom scores", KMeans clustering of unserved drivers, and measured before/after re-simulation).

> **Simulation Transparency:** `detailed_ev_charging_stations.csv` contains static station metadata (5,000 rows, 17 columns) with **no** timestamps, session waits, live outages, or road networks. Every demand arrival, wait time, failure event, and stranding metric is **SIMULATED** from documented assumptions in [config.py](config.py). Map lines are straight-line connections, not actual road routes.

---

## Key Measured Results (Mumbai, SIMULATED)

| Scenario (20 seeds) | `nearest` Stranded | `bedrock` Stranded | Reduction |
|---|---:|---:|---:|
| `normal` | 30.2% | **0.1%** | **-30.1 pp** |
| `blackout` | 35.2% | **0.1%** | **-35.0 pp** |
| `random_failure` | 32.9% | **0.1%** | **-32.8 pp** |
| `evacuation` | 49.3% | **4.0%** | **-45.4 pp** |
| `combined` | 54.7% | **21.6%** | **-33.1 pp** |

- **Wait-Time Predictor (RandomForestRegressor, SIMULATED target):** Trained on 48,974 rows across 12 cities; evaluated on 11,723 rows from 3 unseen holdout cities (**Mumbai, Berlin, Toronto**) → **MAE 9.23 min** vs **15.74 min** mean-guess baseline (**R² = 0.4927**).
- **Planner Impact (Mumbai `combined`, k=5 new 8-spot stations):** `BEDROCK` stranded drops from **18.45% → 16.23%** (**90 additional drivers served**).

---

## Project Structure

```text
├── app.py                      # Streamlit web application (5 pages)
├── config.py                   # All SIMULATED assumptions, paths, and .env config
├── requirements.txt            # Python dependencies
├── .env.example                # Template for GEMINI_API_KEY and GEMINI_MODEL
├── EXPLAIN.md                  # Phase-by-phase outputs, plain-words notes & Q&A
├── docs/
│   ├── PITCH_SLIDES.md         # Hackathon slide outline
│   ├── DEMO_SCRIPT_3MIN.md     # 3-minute live demo script
│   └── JUDGE_QA.md             # Judge questions & answers
└── src/
    ├── geo.py                  # Haversine distance & road-detour helpers
    ├── data/eda.py             # Phase 1 EDA, fact verification, cleaning & charts
    ├── sim/simulator.py        # Phase 2 disaster simulator & nearest baseline
    ├── ml/wait_model.py        # Phase 4 training data generator & RF wait model
    ├── ui/views.py             # Modular Streamlit page renderers + Folium maps
    └── agents/
        ├── bedrock.py          # Phase 3 observe->decide->act optimal router
        ├── wait_predictor.py   # RF wait-time inference wrapper
        ├── risk_agent.py       # Reliability score (0-100) & Low/Medium/High badge
        ├── route_agent.py      # Top-3 station recommender with reasons
        ├── emergency_agent.py  # Disaster comparison & broken-station rerouting
        ├── planner_agent.py    # Doom scores, KMeans siting & re-simulation
        └── orchestrator.py     # Gemini function-calling + English/Hindi fallback
```

---

## How to Run

### 1. Create virtual environment & install dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Optional: Configure Gemini API key (chatbot works offline without it)
Copy `.env.example` to `.env` and set your key:
```env
GEMINI_API_KEY=your_actual_key_here
GEMINI_MODEL=gemini-2.5-flash
```
*(Never commit `.env`. Without a key, the chatbot automatically uses its English/Hindi keyword & regex fallback.)*

### 3. Run the Streamlit app
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Open `http://localhost:8501` in your browser.

### 4. Run individual phase scripts / tests
```powershell
.\.venv\Scripts\python.exe -m src.data.eda
.\.venv\Scripts\python.exe -m src.sim.simulator
.\.venv\Scripts\python.exe -m src.agents.bedrock
.\.venv\Scripts\python.exe -m src.ml.wait_model
.\.venv\Scripts\python.exe -m src.agents.route_agent
.\.venv\Scripts\python.exe -m src.agents.orchestrator
.\.venv\Scripts\python.exe -m src.agents.planner_agent
```
