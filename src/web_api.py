"""Unified FastAPI backend serving the BEDROCK / EVORA Cinematic Command Web App."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
from src.agents.emergency_agent import run_emergency_comparison
from src.agents.orchestrator import orchestrate_query
from src.agents.route_agent import VALID_MODES, recommend_top_stations
from src.doom_dashboard.metrics import (
    ALL_CONNECTORS,
    PERIMETER_BANDS,
    StationFilterParams,
    apply_station_filters,
    compute_kpis,
    load_and_enrich_stations,
)
from src.sim.simulator import VALID_SCENARIOS, get_city_stations

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(title="EV PULSE AI — Predictive EV Charging Intelligence", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

_ENRICHED_CACHE: pd.DataFrame | None = None


def _get_enriched_stations(evacuation_mode: bool = False) -> pd.DataFrame:
    global _ENRICHED_CACHE
    if not evacuation_mode and _ENRICHED_CACHE is not None:
        return _ENRICHED_CACHE
    df = load_and_enrich_stations(evacuation_mode=evacuation_mode)
    if not evacuation_mode:
        _ENRICHED_CACHE = df
    return df


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas values into native JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return [_to_json_safe(rec) for rec in obj.to_dict(orient="records")]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else round(val, 4)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if pd.isna(obj) if not isinstance(obj, (str, bytes, dict, list)) else False:
        return None
    return obj


def _strip_for_speech(text: str) -> str:
    """Clean markdown formatting so browser SpeechSynthesis sounds natural like Alexa."""
    cleaned = re.sub(r"[*_`#>]+", " ", text)
    cleaned = re.sub(r"\n+", ". ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


class RouteRequest(BaseModel):
    city: str = "Mumbai"
    battery_pct: float = Field(default=18.0, ge=3.0, le=100.0)
    connector: str = "Any"
    mode: str = "Fastest"
    hour: int = Field(default=17, ge=0, le=23)
    scenario: str = "normal"
    top_k: int = Field(default=5, ge=1, le=10)
    user_lat: float | None = None
    user_lon: float | None = None


class EmergencyRequest(BaseModel):
    city: str = "Mumbai"
    scenario: str = "blackout"
    seed: int = 0


class DigitalTwinRequest(BaseModel):
    city: str = "Mumbai"
    scenario: str = "combined"
    seed: int = Field(default=0, ge=0, le=999999)
    station_id: str | None = None
    arrival_share: float = Field(default=0.25, ge=0.01, le=0.60)


class ChatRequest(BaseModel):
    query: str
    language: str = "English"
    default_city: str = "Mumbai"
    mode: str = "driver"


class TelemetryRequest(BaseModel):
    evacuation_mode: bool = False
    cities: list[str] = Field(default_factory=list)
    operators: list[str] = Field(default_factory=list)
    charger_types: list[str] = Field(default_factory=list)
    connectors: list[str] = Field(default_factory=list)
    availabilities: list[str] = Field(default_factory=list)
    renewable_only: str = "All"
    perimeter_band: str = "All"
    distance_min: float = 0.0
    distance_max: float = 25.0
    max_cost_usd: float = 1.0
    exclude_anomalies: bool = False
    fragile_only: bool = False
    limit: int = Field(default=200, ge=10, le=5000)


@app.get("/")
def serve_home() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "BEDROCK_EVORA_COMMAND"}


@app.get("/api/bootstrap")
def bootstrap() -> dict[str, Any]:
    df = _get_enriched_stations(evacuation_mode=False)
    real_cities = sorted([c for c in df["City"].unique().tolist() if c != "Anomaly / Random Grid"])
    all_cities = sorted(df["City"].unique().tolist())
    return {
        "total_stations": int(len(df)),
        "real_cities": real_cities,
        "all_cities": all_cities,
        "operators": sorted(df["Station Operator"].unique().tolist()),
        "charger_types": sorted(df["Charger Type"].unique().tolist()),
        "connectors": list(ALL_CONNECTORS),
        "availabilities": ["24/7", "6:00-22:00", "9:00-18:00"],
        "perimeter_bands": list(PERIMETER_BANDS),
        "routing_modes": list(VALID_MODES),
        "scenarios": list(VALID_SCENARIOS),
        "km_per_battery_pct": config.KM_PER_BATTERY_PCT,
        # A browser tile request needs the CARTO key; restrict it to approved origins in CARTO.
        "carto_api_key": config.CARTO_API_KEY,
    }


@app.get("/api/stations")
def station_inventory(city: str = Query(default="Mumbai")) -> dict[str, Any]:
    """Return city station metadata; source records are not verified live locations."""
    try:
        stations = get_city_stations(city)
        return {
            "city": city,
            "count": int(len(stations)),
            "data_source": "repository static station metadata; synthetic/demo-oriented and not independently verified",
            "live_status_available": False,
            "stations": [
                {
                    "station_id": str(row["Station ID"]),
                    "lat": float(row["Latitude"]),
                    "lon": float(row["Longitude"]),
                    "operator": str(row["Station Operator"]),
                    "charger_type": str(row["Charger Type"]),
                    "kw": int(row["Charging Capacity (kW)"]),
                    "connectors": str(row["Connector Types"]),
                    "cost_usd": float(row["Cost (USD/kWh)"]),
                    "availability_label": str(row["Availability"]),
                    "spots": int(row["Parking Spots"]),
                }
                for _, row in stations.iterrows()
            ],
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/route")
def route_stations(req: RouteRequest) -> dict[str, Any]:
    try:
        city_df = get_city_stations(req.city)
        failed_ids: set[str] = set()
        if req.scenario != "normal" and req.scenario in VALID_SCENARIOS:
            sim_snap = run_emergency_comparison(
                city=req.city, scenario=req.scenario, seed=0, return_details=True
            )
            st_df = sim_snap["bedrock"].get("stations_df")
            if st_df is not None and not st_df.empty:
                failed_ids = set(st_df.loc[st_df["failed"], "station_id"].astype(str).tolist())

        rec = recommend_top_stations(
            city=req.city,
            user_lat=req.user_lat,
            user_lon=req.user_lon,
            battery_pct=req.battery_pct,
            connector=req.connector,
            mode=req.mode if req.mode in VALID_MODES else "Fastest",
            hour=req.hour,
            failed_ids=failed_ids,
            scenario=req.scenario if req.scenario in VALID_SCENARIOS else "normal",
            top_k=req.top_k,
        )

        # Include full city station overlay so map displays working vs failed infrastructure
        enriched = _get_enriched_stations(evacuation_mode=(req.scenario in ("evacuation", "combined")))
        city_enriched = enriched[enriched["City"] == req.city].copy()
        city_enriched["failed"] = city_enriched["Station ID"].isin(failed_ids)

        station_points = [
            {
                "station_id": str(row["Station ID"]),
                "lat": float(row["Latitude"]),
                "lon": float(row["Longitude"]),
                "operator": str(row["Station Operator"]),
                "charger_type": str(row["Charger Type"]),
                "kw": int(row["Charging Capacity (kW)"]),
                "connectors": str(row["Connector Types"]),
                "cost_usd": float(row["Cost (USD/kWh)"]),
                "availability": str(row["Availability"]),
                "spots": int(row["Parking Spots"]),
                "users_per_spot": float(row["Users Per Spot"]),
                "routing_score": float(row["Smart Routing Score"]),
                "collapse_risk": float(row["Collapse Risk Score"]),
                "fragile": bool(row["Fragile Node"]),
                "renewable": str(row["Renewable Energy Source"]),
                "failed": bool(row["failed"]),
            }
            for _, row in city_enriched.iterrows()
        ]

        # Ensure user coordinates exist on response
        if "user_lat" not in rec or rec["user_lat"] is None:
            rec["user_lat"] = float(city_df["Latitude"].mean())
            rec["user_lon"] = float(city_df["Longitude"].mean())

        return _to_json_safe(
            {
                "routing": rec,
                "city_stations": station_points,
                "failed_count": len(failed_ids),
                "total_city_stations": len(city_enriched),
            }
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/emergency")
def emergency_simulation(req: EmergencyRequest) -> dict[str, Any]:
    try:
        res = run_emergency_comparison(
            city=req.city,
            scenario=req.scenario,
            seed=req.seed,
            return_details=True,
        )
        # Keep payload concise and fast for UI rendering
        for policy_key in ("nearest", "bedrock"):
            policy_res = res[policy_key]
            if "drivers_df" in policy_res and isinstance(policy_res["drivers_df"], pd.DataFrame):
                ddf = policy_res["drivers_df"]
                policy_res["status_counts"] = {
                    "served": int((ddf["status"] == "served").sum()),
                    "stranded": int((ddf["status"] == "stranded").sum()),
                }
                del policy_res["drivers_df"]
        return _to_json_safe(res)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/bedrock/compare")
def bedrock_compare(req: EmergencyRequest) -> dict[str, Any]:
    """Run existing nearest vs BEDROCK allocation on a reproducible simulated wave."""
    return emergency_simulation(req)


@app.post("/api/digital-twin/run")
def run_digital_twin(req: DigitalTwinRequest) -> dict[str, Any]:
    """Run the existing seeded simulator for a selected disruption or demand surge."""
    supported = {"normal", "station_failure", "blackout", "demand_surge", "random_failure", "evacuation", "combined"}
    if req.scenario not in supported:
        raise HTTPException(status_code=422, detail=f"Unknown scenario. Choose one of: {sorted(supported)}")

    sim_scenario = req.scenario
    failed_ids: list[str] = []
    arrival_share: float | None = None
    if req.scenario == "station_failure":
        if not req.station_id:
            raise HTTPException(status_code=422, detail="station_id is required for station_failure")
        city_stations = get_city_stations(req.city)
        if req.station_id not in set(city_stations["Station ID"].astype(str)):
            raise HTTPException(status_code=422, detail=f"Station {req.station_id} is not in {req.city}")
        sim_scenario = "normal"
        failed_ids = [req.station_id]
    elif req.scenario == "demand_surge":
        sim_scenario = "normal"
        arrival_share = req.arrival_share

    try:
        result = run_emergency_comparison(
            city=req.city,
            scenario=sim_scenario,
            seed=req.seed,
            broken_station_ids=failed_ids,
            arrival_share=arrival_share,
            return_details=True,
        )
        nearest = result["nearest"]
        bedrock = result["bedrock"]
        drivers = bedrock.pop("drivers_df")
        stations = bedrock.pop("stations_df")
        nearest_drivers = nearest.pop("drivers_df")
        nearest.pop("stations_df", None)
        served = int((drivers["status"] == "served").sum())
        unserved = int((drivers["status"] != "served").sum())
        result.update({
            "requested_scenario": req.scenario,
            "scenario": req.scenario,
            "simulator_scenario": sim_scenario,
            "city": req.city,
            "seed": req.seed,
            "is_simulated": True,
            "arrival_share": arrival_share if arrival_share is not None else config.ARRIVAL_SHARE,
            "before_nearest": {
                "served": int((nearest_drivers["status"] == "served").sum()),
                "unserved": int((nearest_drivers["status"] != "served").sum()),
                "stranded_pct": nearest["stranded_pct"],
                "avg_wait_min": nearest["avg_wait_min"],
            },
            "after_bedrock": {
                "served": served,
                "unserved": unserved,
                "stranded_pct": bedrock["stranded_pct"],
                "avg_wait_min": bedrock["avg_wait_min"],
            },
            "affected_evs": drivers.head(150).to_dict(orient="records"),
            "affected_stations": stations.to_dict(orient="records"),
            "unserved_demand": unserved,
        })
        result["nearest"] = nearest
        result["bedrock"] = bedrock
        return _to_json_safe(result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/network/analytics")
def network_analytics(city: str | None = None) -> dict[str, Any]:
    """Return existing station metadata KPIs and explicitly mark them as non-live."""
    request = TelemetryRequest(cities=[city] if city else [], limit=100)
    result = telemetry_dashboard(request)
    result["data_status"] = "static repository metadata; not live telemetry"
    result["live_occupancy_available"] = False
    return result


@app.post("/api/chat")
def voice_or_text_chat(req: ChatRequest) -> dict[str, Any]:
    q = (req.query or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    if req.mode not in {"driver", "operator"}:
        raise HTTPException(status_code=422, detail="mode must be 'driver' or 'operator'")
    out = orchestrate_query(query=q, language=req.language, default_city=req.default_city)
    out["mode"] = req.mode
    out["speech_text"] = _strip_for_speech(out.get("reply", ""))
    return _to_json_safe(out)


@app.post("/api/telemetry")
def telemetry_dashboard(req: TelemetryRequest) -> dict[str, Any]:
    df = _get_enriched_stations(evacuation_mode=req.evacuation_mode)
    filters = StationFilterParams(
        operators=req.operators,
        charger_types=req.charger_types,
        connectors=req.connectors,
        availabilities=req.availabilities,
        renewable_only=req.renewable_only,
        cities=req.cities,
        perimeter_band=req.perimeter_band,
        distance_range_km=(req.distance_min, req.distance_max),
        max_cost_usd=req.max_cost_usd,
        exclude_anomalies=req.exclude_anomalies,
        fragile_only=req.fragile_only,
    )
    filtered = apply_station_filters(df, filters)
    kpis = compute_kpis(filtered)

    if filtered.empty:
        return _to_json_safe(
            {
                "kpis": kpis,
                "operator_chart": [],
                "capacity_cost_chart": [],
                "maintenance_chart": [],
                "top_stations": [],
            }
        )

    op_agg = (
        filtered.groupby("Station Operator", as_index=False)
        .agg(
            avg_users_per_spot=("Users Per Spot", "mean"),
            station_count=("Station ID", "count"),
            avg_kw=("Charging Capacity (kW)", "mean"),
            fragile_nodes=("Fragile Node", "sum"),
        )
        .sort_values("avg_users_per_spot", ascending=False)
    )

    cap_work = filtered.copy()
    cap_work["Cost Tier"] = pd.cut(
        cap_work["Cost (USD/kWh)"],
        bins=[0.0, 0.23, 0.36, 10.0],
        labels=["Low (<=$0.23)", "Mid ($0.24-$0.36)", "High (>$0.36)"],
    ).astype(str)
    cap_agg = (
        cap_work.groupby(["Charging Capacity (kW)", "Cost Tier"], as_index=False)
        .agg(
            avg_usage=("Usage Stats (avg users/day)", "mean"),
            avg_routing=("Smart Routing Score", "mean"),
            stations=("Station ID", "count"),
        )
        .sort_values(["Charging Capacity (kW)", "Cost Tier"])
    )

    maint_order = {"Monthly": 0, "Quarterly": 1, "Annually": 2}
    maint_agg = filtered.groupby("Maintenance Frequency", as_index=False).agg(
        avg_rating=("Reviews (Rating)", "mean"),
        avg_collapse_risk=("Collapse Risk Score", "mean"),
        fragile_pct=("Fragile Node", lambda s: float(s.mean() * 100.0)),
        stations=("Station ID", "count"),
    )
    maint_agg["sort_ord"] = maint_agg["Maintenance Frequency"].map(maint_order).fillna(9)
    maint_agg = maint_agg.sort_values("sort_ord")

    ranked = filtered.sort_values("Smart Routing Score", ascending=False).head(req.limit)
    cols = [
        "Station ID",
        "City",
        "Station Operator",
        "Charger Type",
        "Charging Capacity (kW)",
        "Connector Types",
        "Cost (USD/kWh)",
        "Availability",
        "Parking Spots",
        "Users Per Spot",
        "Smart Routing Score",
        "Collapse Risk Score",
        "Fragile Node",
        "Latitude",
        "Longitude",
    ]
    return _to_json_safe(
        {
            "kpis": kpis,
            "operator_chart": op_agg,
            "capacity_cost_chart": cap_agg,
            "maintenance_chart": maint_agg,
            "top_stations": ranked[cols],
        }
    )
