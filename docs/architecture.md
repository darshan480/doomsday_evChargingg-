# EVORA Architecture Plan

## Overview
EVORA ("The Intelligence Behind Every EV Journey") is decoupled into a responsive **React + Vite + TypeScript + Tailwind + Leaflet + Recharts** frontend (deployable to Vercel) and a modular **Python FastAPI + Scikit-learn + OSRM** backend (deployable to Render/Railway).

## Directory Structure
- `frontend/`: React + Vite + TypeScript SPA with Midnight Navy (`#101827`) dark mobility design system, animated telemetry/route transitions, interactive Leaflet maps, Recharts analytics, and 11 dedicated pages (including Model Intelligence).
- `backend/`:
  - `api/`: FastAPI REST endpoints (`/api/journey/*`, `/api/stations/*`, `/api/battery/analyze`, `/api/agents/orchestrate`, `/api/simulation/*`, `/api/analytics/overview`, `/api/ml/metrics`, `/api/health`).
  - `routing/`: OSRM road-geometry client with explicit fallback notice if OSRM is unreachable, plus deterministic battery energy & multi-stop reachability physics.
  - `services/`: Station ranking engine (`FASTEST`, `CHEAPEST`, `GREENEST`, `SAFEST`), normalized demand-pressure engine, and transparent reliability heuristic.
  - `simulation/`: Seed-deterministic disruption simulator (`outage`, `high_capacity_outage`, `demand_surge` 20/40/60%, `multi_outage`, `selected_outage`) and BEDROCK capacity-aware rerouting + spatial gap planning.
  - `agents/`: 7-agent orchestrator (`Orchestrator`, `Range & Energy`, `Station Analysis`, `Smart Routing`, `Reliability & Risk`, `Disruption`, `Explanation`) with genuine execution traces and offline deterministic fallback.
  - `ml/`: Reproducible offline training pipeline (`python -m backend.ml.train_models`) producing K-Means spatial-demand clusters, demand-pressure scalers, and versioned evaluation metadata (`backend/ml/artifacts/`).
- `data/`: Preserves `detailed_ev_charging_stations.csv`, stores processed subsets under `data/processed/`, and quality reports under `data/reports/`.
