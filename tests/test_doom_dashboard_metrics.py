"""Unit tests for the modular Doomsday EV Dashboard metrics, ML hook, charts, and background layer."""

from __future__ import annotations

import pandas as pd

from src.doom_dashboard.background import (
    BackgroundConfig,
    build_background_css_and_markup,
    export_background_html,
    export_background_png,
)
from src.doom_dashboard.charts import (
    build_capacity_cost_usage_chart,
    build_maintenance_reliability_chart,
    build_operator_stampede_chart,
    build_station_map,
)
from src.doom_dashboard.metrics import (
    REQUIRED_RAW_COLUMNS,
    StationFilterParams,
    apply_station_filters,
    attach_ml_predictions,
    compute_kpis,
    load_and_enrich_stations,
)


def test_load_and_enrich_all_5000_stations() -> None:
    df = load_and_enrich_stations("d:/EV/detailed_ev_charging_stations.csv")
    assert len(df) == 5000
    for col in REQUIRED_RAW_COLUMNS:
        assert col in df.columns

    # Exact derived metrics checks
    assert (df["Station Age"] == (2026 - df["Installation Year"])).all()
    expected_ups = (df["Usage Stats (avg users/day)"] / df["Parking Spots"]).round(2)
    assert (df["Users Per Spot"] == expected_ups).all()

    expected_fragile = (
        (df["Maintenance Frequency"] == "Annually")
        & (df["Usage Stats (avg users/day)"] >= 80)
        & (df["Availability"] != "24/7")
    )
    assert (df["Fragile Node"] == expected_fragile).all()
    assert int(df["Is Anomaly"].sum()) == 500
    assert df["Collapse Risk Score"].between(0.0, 100.0).all()
    assert df["Smart Routing Score"].between(0.0, 100.0).all()


def test_ml_prediction_hook_and_blending() -> None:
    df = load_and_enrich_stations("d:/EV/detailed_ev_charging_stations.csv").head(50)
    preds = pd.DataFrame(
        {
            "Station ID": df["Station ID"].iloc[:10].tolist(),
            "predicted_wait_min": [5.0, 12.0, 20.0, 30.0, 45.0, 60.0, 15.0, 8.0, 50.0, 2.0],
        }
    )

    merged_no_blend = attach_ml_predictions(df, preds, blend_weight=0.0)
    assert int(merged_no_blend["Has ML Prediction"].sum()) == 10
    assert (merged_no_blend["Smart Routing Score"] == df["Smart Routing Score"]).all()

    merged_blended = attach_ml_predictions(df, preds, blend_weight=0.3)
    assert int(merged_blended["Has ML Prediction"].sum()) == 10
    assert not (
        merged_blended.loc[merged_blended["Has ML Prediction"], "Smart Routing Score"]
        == df.loc[merged_blended["Has ML Prediction"], "Smart Routing Score"]
    ).all()


def test_filters_and_kpis() -> None:
    df = load_and_enrich_stations("d:/EV/detailed_ev_charging_stations.csv")
    filters = StationFilterParams(
        operators=["Tesla", "Ionity"],
        connectors=["CCS"],
        availabilities=["24/7"],
        renewable_only="Yes",
        max_cost_usd=0.35,
        exclude_anomalies=True,
    )
    filtered = apply_station_filters(df, filters)
    assert not filtered.empty
    assert filtered["Station Operator"].isin(["Tesla", "Ionity"]).all()
    assert filtered["Connector Types"].str.contains("CCS").all()
    assert (filtered["Availability"] == "24/7").all()
    assert (filtered["Renewable Energy Source"] == "Yes").all()
    assert (filtered["Cost (USD/kWh)"] <= 0.35).all()
    assert (~filtered["Is Anomaly"]).all()

    kpis = compute_kpis(filtered)
    assert kpis["total_stations"] == len(filtered)
    assert kpis["grid_bound_share_pct"] == 0.0

    empty_kpis = compute_kpis(filtered.iloc[0:0])
    assert empty_kpis["total_stations"] == 0


def test_background_and_chart_builders() -> None:
    cfg = BackgroundConfig(enabled=True, mode="Doomsday Evacuation", pulse_enabled=True)
    css, html = build_background_css_and_markup(cfg)
    assert "doom-bg-root" in html
    assert "doomReactorPulse" in css

    exported_html = export_background_html(cfg)
    assert "<!doctype html>" in exported_html.lower()

    png_bytes = export_background_png(cfg, width=320, height=180)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    df = load_and_enrich_stations("d:/EV/detailed_ev_charging_stations.csv").head(120)
    deck = build_station_map(df, color_by="Users Per Spot")
    assert len(deck.layers) == 1
    assert build_operator_stampede_chart(df) is not None
    assert build_capacity_cost_usage_chart(df) is not None
    assert build_maintenance_reliability_chart(df) is not None
