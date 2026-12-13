# EV PULSE AI Repository Audit and Migration Plan

**Audit date:** 2026-12-13  
**Repository:** `D:\EV` (`darshan480/doomsday_evChargingg-`)  
**Scope:** Read-only inventory and architecture audit before Phase 1 changes.

## Repository state

- The working directory is the existing repository, with `origin` pointing to the expected GitHub repository.
- The branch was `main`, aligned with `origin/main`, and the working tree was clean at audit start.
- Current commit `bbac8fd` is the clean recovery point for this work. No separate project, branch, or checkout was created.
- Python 3.14.3 is available in the repository's `.venv`; Node.js 24.14.0 and npm 11.9.0 are available.
- No prior whole-repository audit was found. The existing `data/reports/data_quality_report.json` is a dataset audit and was reused.

## Existing functionality to preserve

- `src/agents/bedrock.py` implements capacity-aware assignment using SciPy's `linear_sum_assignment` and low-battery priority.
- `src/sim/simulator.py` and `src/agents/emergency_agent.py` provide seeded, explicitly simulated disruption scenarios and a nearest-policy baseline.
- `src/agents/route_agent.py`, `wait_predictor.py`, `risk_agent.py`, `planner_agent.py`, and `orchestrator.py` implement station ranking, simulated wait estimation, risk/planning, and Gemini plus deterministic fallback behavior.
- `src/web_api.py` exposes FastAPI endpoints for health, bootstrap metadata, route recommendations, emergency simulation, chat, and telemetry.
- `app.py` and `src/ui/views.py` provide a separate Streamlit application.
- The station CSVs and derived reports are retained. Existing documentation correctly warns that station metadata has no real session history, live queue, live availability, outage telemetry, or road graph.

## Gaps and risks found

1. `requirements.txt` omits FastAPI and Uvicorn even though `src/web_api.py` imports FastAPI. The local virtual environment has both installed, so a clean install from the manifest cannot be assumed to reproduce the API.
2. `frontend/` is a Vite/React configuration shell. Its HTML imports `/src/main.tsx`, but `frontend/src` does not exist and no `node_modules` directory is present. The documented React application is not implemented or buildable yet.
3. The implemented web UI is currently the vanilla JS app under `src/web/`; the Streamlit app is another working interface. Neither is the planned React UI.
4. `docs/architecture.md` describes planned modules and routes that do not exist in the current backend (for example `backend/api`, routing services, model training entrypoint, and the listed React pages). Treat it as a target sketch, not evidence of shipped functionality.
5. The existing dataset report is useful and should not be regenerated as part of the audit. It documents static metadata and anomalies; it does not validate any live data integration.
6. The repository has no database integration, vehicle persistence, verified station-status feed, session-data forecasting pipeline, or production authentication. Gemini's API key is a server-side provider credential, not end-user authentication.
7. `src/web_api.py` configures wildcard CORS. If the API is exposed beyond a local/demo environment, origins and API access controls need an explicit deployment policy.

## Environment and compatibility

Python 3.14.3 is installed in `.venv`. The environment already contains compatible installed distributions for FastAPI 0.168.0, Uvicorn 0.56.0, Pydantic 2.14.4, pandas 3.1.2, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.8.0, Streamlit 1.68.0, and google-genai 3.9.0. This is an environment inventory, not a clean-install compatibility guarantee. No packages were installed or upgraded during the audit.

Node.js and npm are available, but the absent React source and `node_modules` mean frontend build compatibility has not been verified. No frontend dependencies were installed.

## Safe migration plan

Keep the existing repository and preserve `src/`, `data/`, `artifacts/`, BEDROCK, simulator, and both current interfaces while migration proceeds incrementally.

1. **Phase 1 — Foundation:** Record this audit, make the Python dependency manifest include the already-used API server packages, and keep current launch paths intact. Do not move or delete existing code.
2. **Phase 2 — Data:** Continue treating the existing station inventory as static metadata; document source provenance and audit outputs. Evaluate session datasets separately before using them for forecasting.
3. **Phase 3 — Forecasting:** Establish a reproducible baseline and only train on timestamped charging sessions for real temporal demand claims. Keep simulated queue predictions explicitly labeled.
4. **Phase 4 — Routing:** Add a routing adapter with provenance and explicit fallback state; keep straight-line estimates labeled as estimates and do not present them as road routes.
5. **Phase 5 — BEDROCK:** Extend the existing optimizer behind a stable service boundary and add connector/capacity feasibility constraints before using it for new workflows.
6. **Phase 6 — Digital Twin:** Extend the seeded simulator with auditable event/state outputs while retaining current scenarios and baseline comparisons.
7. **Phase 7 — Agents:** Keep deterministic backend tools as the source of calculations; treat Gemini as an optional tool selector/explainer and clearly expose demo fallback state.
8. **Phase 8 — Frontend:** Build the React client only after its API contracts are established. Preserve the current Streamlit and vanilla JS interfaces until the replacement is complete and verified.
9. **Phases 9–10 — Integration and demo:** Verify connected workflows, document limits, and report only reproducible measured results.

## Phase 1 scope and checkpoint

The current clean commit `bbac8fd` is the pre-change checkpoint. Phase 1 is limited to this audit record and declaring FastAPI/Uvicorn in `requirements.txt`; it does not restructure directories, overwrite data, install packages, or remove existing applications. The relevant existing API regression test is `tests/test_web_api.py`.

## Not yet verified

- A clean Python 3.14 install from `requirements.txt`.
- A frontend build (React source is absent).
- External routing, weather, station-status, or charging-session data access.
- Production deployment controls, including authentication and restrictive CORS.
