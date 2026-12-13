"""End-to-end verification for BEDROCK // EVORA FastAPI routes and payloads."""

from src.web_api import (
    ChatRequest,
    EmergencyRequest,
    RouteRequest,
    TelemetryRequest,
    app,
    bootstrap,
    emergency_simulation,
    health,
    route_stations,
    serve_home,
    telemetry_dashboard,
    voice_or_text_chat,
)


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
