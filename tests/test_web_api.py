"""End-to-end verification for BEDROCK // EVORA FastAPI routes and payloads."""

from src.web_api import (
    ChatRequest,
    EmergencyRequest,
    RouteRequest,
    TelemetryRequest,
    app,
    bootstrap,
    bedrock_compare,
    DigitalTwinRequest,
    emergency_simulation,
    health,
    route_stations,
    run_digital_twin,
    station_inventory,
    serve_home,
    telemetry_dashboard,
    voice_or_text_chat,
)
import config


def test_app_routes_and_html_shell() -> None:
    route_paths = {getattr(r, "path", None) for r in app.routes}
    for expected in ("/", "/api/health", "/api/bootstrap", "/api/route", "/api/emergency", "/api/chat", "/api/telemetry"):
        assert expected in route_paths

    assert health()["status"] == "ok"
    home_resp = serve_home()
    assert home_resp.path.endswith("index.html")


def test_bootstrap_route_emergency_chat_and_telemetry() -> None:
    boot = bootstrap()
    assert boot["total_stations"] == 5000
    assert "Mumbai" in boot["real_cities"]
    assert boot["carto_api_key"] == config.CARTO_API_KEY

    route_out = route_stations(
        RouteRequest(
            city="Mumbai",
            battery_pct=20,
            connector="CCS",
            mode="Fastest",
            hour=17,
            scenario="blackout",
            top_k=4,
        )
    )
    assert route_out["total_city_stations"] > 200
    assert len(route_out["routing"]["recommendations"]) > 0
    assert route_out["routing"]["recommendations"][0]["Station Operator"]

    sim_out = emergency_simulation(EmergencyRequest(city="Mumbai", scenario="blackout", seed=0))
    assert "nearest" in sim_out and "bedrock" in sim_out

    chat_out = voice_or_text_chat(
        ChatRequest(
            query="Where can I charge fastest in Mumbai with 15% battery and CCS?",
            language="English",
        )
    )
    assert chat_out["reply"]
    assert chat_out["speech_text"]
    assert chat_out["trace"]

    tel_out = telemetry_dashboard(TelemetryRequest(renewable_only="Yes", max_cost_usd=0.45, limit=50))
    assert tel_out["kpis"]["grid_bound_share_pct"] == 0.0
    assert len(tel_out["top_stations"]) == 50


def test_driver_station_inventory_and_bedrock_endpoint() -> None:
    inventory = station_inventory("Mumbai")
    assert inventory["count"] == 315
    assert inventory["live_status_available"] is False
    assert inventory["stations"]

    comparison = bedrock_compare(EmergencyRequest(city="Mumbai", scenario="normal", seed=1))
    assert comparison["nearest"]["n_drivers"] == comparison["bedrock"]["n_drivers"]
    assert comparison["is_simulated"] is True


def test_digital_twin_demand_surge_and_selected_station_failure() -> None:
    surge = run_digital_twin(
        DigitalTwinRequest(city="Mumbai", scenario="demand_surge", seed=2, arrival_share=0.30)
    )
    assert surge["requested_scenario"] == "demand_surge"
    assert surge["arrival_share"] == 0.30
    assert surge["is_simulated"] is True
    assert surge["before_nearest"]["served"] + surge["before_nearest"]["unserved"] > 0
    assert surge["after_bedrock"]["served"] + surge["after_bedrock"]["unserved"] == surge["bedrock"]["n_drivers"]
    assert surge["affected_stations"]

    station_id = station_inventory("Mumbai")["stations"][0]["station_id"]
    failure = run_digital_twin(
        DigitalTwinRequest(city="Mumbai", scenario="station_failure", seed=2, station_id=station_id)
    )
    failed = [station for station in failure["affected_stations"] if station["failed"]]
    assert [station["station_id"] for station in failed] == [station_id]
