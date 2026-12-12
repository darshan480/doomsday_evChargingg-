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
