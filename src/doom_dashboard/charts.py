"""Interactive PyDeck map and Altair telemetry visualizations for the Doomsday EV Dashboard."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk


def _apply_obsidian_chart_theme(chart: alt.Chart | alt.LayerChart) -> alt.Chart | alt.LayerChart:
    """Apply consistent transparent obsidian-card styling to Altair charts."""
    return (
        chart.configure(background="transparent")
        .configure_view(strokeOpacity=0)
        .configure_axis(
            labelColor="#CBD5E1",
            titleColor="#E2E8F0",
            gridColor="rgba(148, 163, 184, 0.14)",
            domainColor="rgba(148, 163, 184, 0.30)",
            tickColor="rgba(148, 163, 184, 0.30)",
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor="#CBD5E1",
            titleColor="#E2E8F0",
            orient="top",
        )
        .configure_title(
            color="#F8FAFC",
            fontSize=14,
            anchor="start",
        )
    )


def _compute_rgb_color(
    series: pd.Series,
    color_by: str,
) -> list[list[int]]:
    """Map Users Per Spot (green->amber->crimson) or Smart Routing Score (crimson->amber->emerald)."""
    vals = pd.to_numeric(series, errors="coerce").fillna(0.0)
    if color_by == "Users Per Spot":
        # 0..60+ users/spot -> Emerald (healthy) to Amber to Crimson (stampede)
        t = (vals / 50.0).clip(0.0, 1.0).to_numpy()
    else:
        # Smart Routing Score 0..100 -> Invert so 100 is Emerald (best) and 0 is Crimson (worst)
        t = (1.0 - (vals / 100.0).clip(0.0, 1.0)).to_numpy()

    colors: list[list[int]] = []
    for v in t:
        if v < 0.5:
            # Emerald #10B981 (16,185,129) -> Amber #F59E0B (245,158,11)
            k = v / 0.5
            r = int(16 + (245 - 16) * k)
            g = int(185 + (158 - 185) * k)
            b = int(129 + (11 - 129) * k)
        else:
            # Amber #F59E0B (245,158,11) -> Crimson #EF4444 (239,68,68)
            k = (v - 0.5) / 0.5
            r = int(245 + (239 - 245) * k)
            g = int(158 + (68 - 158) * k)
            b = int(11 + (68 - 11) * k)
        colors.append([r, g, b, 210])
    return colors


def build_station_map(
    df: pd.DataFrame,
    color_by: str = "Smart Routing Score",
) -> pdk.Deck:
    """Build an interactive PyDeck ScatterplotLayer map sized by kW with full telemetry tooltips."""
    if df.empty:
        view_state = pdk.ViewState(latitude=20.0, longitude=0.0, zoom=1.4, pitch=0)
        return pdk.Deck(
            layers=[],
            initial_view_state=view_state,
            map_provider="carto",
            map_style=pdk.map_styles.CARTO_DARK,
        )

    map_df = pd.DataFrame(
        {
            "lat": pd.to_numeric(df["Latitude"], errors="coerce"),
            "lon": pd.to_numeric(df["Longitude"], errors="coerce"),
            "station_id": df["Station ID"].astype(str),
            "city": df["City"].astype(str),
            "operator": df["Station Operator"].astype(str),
            "charger_type": df["Charger Type"].astype(str),
            "kw": df["Charging Capacity (kW)"].round(0).astype(int),
            "connectors": df["Connector Types"].astype(str),
            "cost_usd": df["Cost (USD/kWh)"].map(lambda x: f"${x:.2f}"),
            "availability": df["Availability"].astype(str),
            "distance_km": df["Distance to City (km)"].map(lambda x: f"{x:.1f} km"),
            "usage_day": df["Usage Stats (avg users/day)"].round(0).astype(int),
            "spots": df["Parking Spots"].round(0).astype(int),
            "users_per_spot": df["Users Per Spot"].map(lambda x: f"{x:.2f}"),
            "renewable": df["Renewable Energy Source"].astype(str),
            "rating": df["Reviews (Rating)"].map(lambda x: f"{x:.1f}"),
            "maintenance": df["Maintenance Frequency"].astype(str),
            "station_age": df["Station Age"].round(0).astype(int),
            "fragile_label": np.where(df["Fragile Node"], "YES (FRAGILE)", "No"),
            "collapse_risk": df["Collapse Risk Score"].map(lambda x: f"{x:.1f}"),
            "routing_score": df["Smart Routing Score"].map(lambda x: f"{x:.1f}"),
            "ml_pred_display": np.where(
                df["Has ML Prediction"] if "Has ML Prediction" in df.columns else False,
                df["ML Prediction"].fillna(0.0).map(lambda x: f"{x:.2f}"),
                "N/A",
            ),
        }
    ).dropna(subset=["lat", "lon"])

    metric_series = (
        df.loc[map_df.index, "Users Per Spot"]
        if color_by == "Users Per Spot"
        else df.loc[map_df.index, "Smart Routing Score"]
    )
    map_df["fill_color"] = _compute_rgb_color(metric_series, color_by=color_by)

    # Radius in meters (kept legible both globally and at city zoom)
    kw_vals = df.loc[map_df.index, "Charging Capacity (kW)"].fillna(50.0)
    span_lat = float(map_df["lat"].max() - map_df["lat"].min())
    span_lon = float(map_df["lon"].max() - map_df["lon"].min())
    max_span = max(span_lat, span_lon)

    if max_span > 40:
        zoom = 1.35
        base_scale = 2600.0
        min_px, max_px = 3, 14
    elif max_span > 5:
        zoom = 5.0
        base_scale = 240.0
        min_px, max_px = 4, 16
    else:
        zoom = 10.6
        base_scale = 28.0
        min_px, max_px = 5, 18

    map_df["radius_m"] = (np.sqrt(kw_vals.clip(lower=10.0)) * base_scale).round(1)

    center_lat = float(map_df["lat"].median())
    center_lon = float(map_df["lon"].median())
    view_state = pdk.ViewState(latitude=center_lat, longitude=center_lon, zoom=zoom, pitch=12)

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position="[lon, lat]",
        get_fill_color="fill_color",
        get_line_color="[248, 250, 252, 90]",
        get_radius="radius_m",
        radius_min_pixels=min_px,
        radius_max_pixels=max_px,
        stroked=True,
        line_width_min_pixels=1,
        pickable=True,
        auto_highlight=True,
    )

    tooltip = {
        "html": (
            "<div style='font-family:Inter,sans-serif;font-size:12px;line-height:1.45;'>"
            "<div style='font-weight:700;color:#34D399;margin-bottom:4px;'>"
            "{station_id} &bull; {city}</div>"
            "<div><b>Operator:</b> {operator} &nbsp;|&nbsp; <b>Charger:</b> {charger_type}</div>"
            "<div><b>Capacity:</b> {kw} kW &nbsp;|&nbsp; <b>Connectors:</b> {connectors}</div>"
            "<div><b>Cost:</b> {cost_usd}/kWh &nbsp;|&nbsp; <b>Hours:</b> {availability}</div>"
            "<div><b>Dist to City:</b> {distance_km} &nbsp;|&nbsp; <b>Age:</b> {station_age} yrs</div>"
            "<div><b>Demand:</b> {usage_day}/day &nbsp;|&nbsp; <b>Spots:</b> {spots} &nbsp;|&nbsp; "
            "<b>Users/Spot:</b> {users_per_spot}</div>"
            "<div><b>Renewable:</b> {renewable} &nbsp;|&nbsp; <b>Maint:</b> {maintenance} &nbsp;|&nbsp; "
            "<b>Rating:</b> {rating}</div>"
            "<div style='margin-top:4px;padding-top:4px;border-top:1px solid rgba(148,163,184,0.25);'>"
            "<b>Routing Score:</b> {routing_score} &nbsp;|&nbsp; <b>Collapse Risk:</b> {collapse_risk} &nbsp;|&nbsp; "
            "<b>Fragile:</b> {fragile_label} &nbsp;|&nbsp; <b>ML:</b> {ml_pred_display}</div>"
            "</div>"
        ),
        "style": {
            "backgroundColor": "rgba(7, 11, 17, 0.94)",
            "color": "#F8FAFC",
            "border": "1px solid rgba(16, 185, 129, 0.5)",
            "borderRadius": "8px",
            "padding": "8px 10px",
        },
    }

    return pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        map_provider="carto",
        map_style=pdk.map_styles.CARTO_DARK,
        tooltip=tooltip,
    )


def build_operator_stampede_chart(df: pd.DataFrame) -> alt.Chart:
    """Bar chart showing Users Per Spot congestion pressure by Station Operator."""
    agg = (
        df.groupby("Station Operator", as_index=False)
        .agg(
            avg_users_per_spot=("Users Per Spot", "mean"),
            station_count=("Station ID", "count"),
            avg_kw=("Charging Capacity (kW)", "mean"),
            fragile_nodes=("Fragile Node", "sum"),
        )
        .sort_values("avg_users_per_spot", ascending=False)
    )

    chart = (
        alt.Chart(agg)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
        .encode(
            x=alt.X("avg_users_per_spot:Q", title="Avg Users / Spot"),
            y=alt.Y("Station Operator:N", sort="-x", title=None),
            color=alt.Color(
                "avg_users_per_spot:Q",
                scale=alt.Scale(range=["#10B981", "#F59E0B", "#EF4444"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Station Operator:N", title="Operator"),
                alt.Tooltip("avg_users_per_spot:Q", title="Avg Users/Spot", format=".2f"),
                alt.Tooltip("station_count:Q", title="Stations"),
                alt.Tooltip("avg_kw:Q", title="Avg kW", format=".0f"),
                alt.Tooltip("fragile_nodes:Q", title="Fragile Nodes"),
            ],
        )
        .properties(height=285, padding={"left": 6, "top": 10, "right": 14, "bottom": 6})
    )
    return _apply_obsidian_chart_theme(chart)


def build_capacity_cost_usage_chart(df: pd.DataFrame) -> alt.Chart:
    """Grouped bar chart linking Charging Capacity (kW) & Cost Tier to Avg Daily Usage."""
    work = df.copy()
    cost_bins = pd.cut(
        work["Cost (USD/kWh)"],
        bins=[0.0, 0.23, 0.36, 10.0],
        labels=["Low (<=$0.23)", "Mid ($0.24-$0.36)", "High (>$0.36)"],
    )
    work["Cost Tier"] = cost_bins.astype(str)
    work["Capacity Label"] = work["Charging Capacity (kW)"].round(0).astype(int).astype(str) + " kW"

    agg = work.groupby(["Charging Capacity (kW)", "Capacity Label", "Cost Tier"], as_index=False).agg(
        avg_usage=("Usage Stats (avg users/day)", "mean"),
        avg_cost=("Cost (USD/kWh)", "mean"),
        avg_routing=("Smart Routing Score", "mean"),
        stations=("Station ID", "count"),
    )

    chart = (
        alt.Chart(agg)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(
                "Capacity Label:N",
                sort=["22 kW", "50 kW", "150 kW", "350 kW"],
                title="Charging Capacity Tier",
            ),
            xOffset=alt.XOffset("Cost Tier:N"),
            y=alt.Y("avg_usage:Q", title="Avg Daily Users"),
            color=alt.Color(
                "Cost Tier:N",
                scale=alt.Scale(
                    domain=["Low (<=$0.23)", "Mid ($0.24-$0.36)", "High (>$0.36)"],
                    range=["#10B981", "#22D3EE", "#F59E0B"],
                ),
                title="Cost Tier",
            ),
            tooltip=[
                alt.Tooltip("Capacity Label:N", title="Capacity"),
                alt.Tooltip("Cost Tier:N", title="Cost Tier"),
                alt.Tooltip("avg_usage:Q", title="Avg Usage/Day", format=".1f"),
                alt.Tooltip("avg_cost:Q", title="Avg Cost ($/kWh)", format="$.3f"),
                alt.Tooltip("avg_routing:Q", title="Avg Routing Score", format=".1f"),
                alt.Tooltip("stations:Q", title="Stations"),
            ],
        )
        .properties(height=270, padding={"left": 6, "top": 8, "right": 14, "bottom": 6})
    )
    return _apply_obsidian_chart_theme(chart)


def build_maintenance_reliability_chart(df: pd.DataFrame) -> alt.LayerChart:
    """Dual-series comparison of Maintenance Frequency against Rating & Collapse Risk."""
    order = ["Monthly", "Quarterly", "Annually"]
    agg = df.groupby("Maintenance Frequency", as_index=False).agg(
        avg_rating=("Reviews (Rating)", "mean"),
        avg_collapse_risk=("Collapse Risk Score", "mean"),
        fragile_pct=("Fragile Node", lambda s: float(s.mean() * 100.0)),
        stations=("Station ID", "count"),
    )
    # Keep deterministic cadence ordering
    agg["order_idx"] = agg["Maintenance Frequency"].map({k: i for i, k in enumerate(order)}).fillna(9)
    agg = agg.sort_values("order_idx")

    base = alt.Chart(agg).encode(
        x=alt.X("Maintenance Frequency:N", sort=order, title="Maintenance Cadence"),
        tooltip=[
            alt.Tooltip("Maintenance Frequency:N", title="Maintenance"),
            alt.Tooltip("avg_collapse_risk:Q", title="Avg Collapse Risk", format=".1f"),
            alt.Tooltip("avg_rating:Q", title="Avg Rating (3-5)", format=".2f"),
            alt.Tooltip("fragile_pct:Q", title="Fragile Share %", format=".1f"),
            alt.Tooltip("stations:Q", title="Stations"),
        ],
    )

    bars = base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, opacity=0.82).encode(
        y=alt.Y("avg_collapse_risk:Q", title="Collapse Risk (0-100)"),
        color=alt.Color(
            "Maintenance Frequency:N",
            scale=alt.Scale(domain=order, range=["#10B981", "#F59E0B", "#EF4444"]),
            legend=None,
        ),
    )

    line = base.mark_line(color="#38BDF8", strokeWidth=2.6, point=alt.OverlayMarkDef(color="#38BDF8", size=70)).encode(
        y=alt.Y(
            "avg_rating:Q",
            title="Avg Rating (3-5)",
            scale=alt.Scale(domain=[3.0, 5.0]),
        )
    )

    layered = alt.layer(bars, line).resolve_scale(y="independent").properties(
        height=270,
        padding={"left": 6, "top": 8, "right": 18, "bottom": 6},
    )
    return _apply_obsidian_chart_theme(layered)
