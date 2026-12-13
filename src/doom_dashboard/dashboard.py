"""Reusable self-contained Doomsday EV Charging Demand & Survival Routing Dashboard UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.doom_dashboard.background import (
    DEFAULT_BACKGROUND_CONFIG,
    MODE_PALETTES,
    BackgroundConfig,
    build_background_css_and_markup,
    encode_image_to_data_uri,
    export_background_html,
    export_background_png,
    resolve_palette,
)
from src.doom_dashboard.charts import (
    build_capacity_cost_usage_chart,
    build_maintenance_reliability_chart,
    build_operator_stampede_chart,
    build_station_map,
)
from src.doom_dashboard.metrics import (
    ALL_CONNECTORS,
    PERIMETER_BANDS,
    StationFilterParams,
    apply_station_filters,
    attach_ml_predictions,
    compute_kpis,
    derive_station_metrics,
    load_raw_stations,
)


@st.cache_data(show_spinner=False)
def _cached_load_raw(data_path_str: str | None) -> pd.DataFrame:
    return load_raw_stations(data_path=data_path_str)


def _format_filter_summary(
    filtered_count: int,
    total_count: int,
    filters: StationFilterParams,
) -> str:
    parts: list[str] = [f"{filtered_count:,} / {total_count:,} stations"]
    if filters.cities:
        parts.append(f"Cities: {', '.join(filters.cities[:3])}" + ("..." if len(filters.cities) > 3 else ""))
    if filters.operators:
        parts.append(f"Ops: {', '.join(filters.operators)}")
    if filters.connectors:
        parts.append(f"Plugs: {', '.join(filters.connectors)}")
    if filters.renewable_only != "All":
        parts.append(f"Renewable: {filters.renewable_only}")
    if filters.perimeter_band != "All":
        parts.append(filters.perimeter_band)
    parts.append(f"Max ${filters.max_cost_usd:.2f}/kWh")
    return " | ".join(parts)


def _render_kpi_cards(kpis: dict[str, Any]) -> None:
    cols = st.columns(6)
    cards = [
        (
            "Total Stations",
            f"{kpis['total_stations']:,}",
            f"{kpis['fragile_nodes_count']} fragile ({kpis['fragile_share_pct']:.1f}%)",
        ),
        (
            "Avg Daily Users",
            f"{kpis['avg_daily_users']:.1f}",
            "mean users / day",
        ),
        (
            "Users Per Spot",
            f"{kpis['avg_users_per_spot']:.2f}",
            "congestion pressure",
        ),
        (
            "Grid-Bound Share",
            f"{kpis['grid_bound_share_pct']:.1f}%",
            "Renewable == 'No'",
        ),
        (
            "Avg Charging Cost",
            f"${kpis['avg_cost_usd']:.3f}",
            "USD / kWh",
        ),
        (
            "Routing / Risk",
            f"{kpis['avg_routing_score']:.1f}",
            f"Collapse Risk: {kpis['avg_collapse_risk']:.1f} / 100",
        ),
    ]
    for col, (label, value, sub) in zip(cols, cards):
        with col:
            st.markdown(
                f'<div class="doom-kpi-card">'
                f'<div class="doom-kpi-label">{label}</div>'
                f'<div class="doom-kpi-value">{value}</div>'
                f'<div class="doom-kpi-sub">{sub}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )


def render_doom_dashboard(
    data_path: str | Path | None = None,
    ml_predictions: pd.DataFrame | str | Path | None = None,
    ml_prediction_col: str | None = None,
    ml_blend_weight: float = 0.0,
    background_config: BackgroundConfig | None = None,
    key_prefix: str = "doom",
    filters_in_sidebar: bool = True,
) -> pd.DataFrame:
    """Render the self-contained Doomsday EV Survival & Routing Dashboard.

    Returns the filtered, ranked DataFrame so parent applications can chain further logic.
    """
    raw_df = _cached_load_raw(str(data_path) if data_path is not None else None)
    base_bg = background_config or DEFAULT_BACKGROUND_CONFIG

    # Determine filter container (sidebar for standalone app, top expander if embedded inline)
    filter_host = (
        st.sidebar
        if filters_in_sidebar
        else st.expander("Filters, Threat Mode & Backdrop Controls", expanded=False)
    )

    with filter_host:
        st.markdown("### Command Mode & Backdrop")
        mode_options = list(MODE_PALETTES.keys())
        default_mode_idx = mode_options.index(base_bg.mode) if base_bg.mode in mode_options else 0
        active_mode = st.selectbox(
            "Threat / Evacuation Mode",
            options=mode_options,
            index=default_mode_idx,
            key=f"{key_prefix}_mode",
        )
        evacuation_mode = active_mode == "Doomsday Evacuation"

        with st.expander("Doom + EV Backdrop Layer", expanded=False):
            bg_enabled = st.toggle(
                "Enable Doom Energy Backdrop",
                value=base_bg.enabled,
                key=f"{key_prefix}_bg_enabled",
            )
            pulse_enabled = st.toggle(
                "Reactor Grid Pulse",
                value=base_bg.pulse_enabled,
                key=f"{key_prefix}_pulse_enabled",
            )
            img_opacity = st.slider(
                "Doom Image Visibility",
                min_value=0.0,
                max_value=0.75,
                value=float(base_bg.image_opacity),
                step=0.03,
                key=f"{key_prefix}_img_opacity",
            )
            grid_opacity = st.slider(
                "EV Power-Grid Intensity",
                min_value=0.05,
                max_value=0.85,
                value=float(base_bg.grid_opacity),
                step=0.05,
                key=f"{key_prefix}_grid_opacity",
            )
            uploaded_bg = st.file_uploader(
                "Optional Doctor Doom Image",
                type=["png", "jpg", "jpeg", "webp"],
                key=f"{key_prefix}_bg_upload",
            )
            custom_source = base_bg.custom_image_source
            if uploaded_bg is not None:
                custom_source = encode_image_to_data_uri(uploaded_bg.getvalue())

            active_bg = BackgroundConfig(
                enabled=bg_enabled,
                mode=active_mode,
                custom_image_source=custom_source,
                image_opacity=img_opacity,
                grid_opacity=grid_opacity,
                pulse_enabled=pulse_enabled,
                card_opacity=base_bg.card_opacity,
            )

            dl_c1, dl_c2 = st.columns(2)
            with dl_c1:
                st.download_button(
                    "Export HTML",
                    data=export_background_html(active_bg),
                    file_name="doom_ev_background.html",
                    mime="text/html",
                    key=f"{key_prefix}_dl_bg_html",
                    use_container_width=True,
                )
            with dl_c2:
                st.download_button(
                    "Export PNG",
                    data=export_background_png(active_bg),
                    file_name="doom_ev_background.png",
                    mime="image/png",
                    key=f"{key_prefix}_dl_bg_png",
                    use_container_width=True,
                )

    # Ensure active_bg exists even when expander above wasn't interacted with (Streamlit still runs its body)
    enriched_df = derive_station_metrics(raw_df, evacuation_mode=evacuation_mode)

    # Optional external ML predictions hook (programmatic arg or uploaded CSV)
    active_ml = ml_predictions
    active_ml_col = ml_prediction_col
    active_blend = ml_blend_weight
    with filter_host:
        with st.expander("External ML Predictions Hook", expanded=False):
            uploaded_ml = st.file_uploader(
                "Merge Predictions CSV by Station ID",
                type=["csv"],
                key=f"{key_prefix}_ml_upload",
            )
            if uploaded_ml is not None:
                active_ml = pd.read_csv(uploaded_ml)
                active_blend = st.slider(
                    "Blend ML Signal into Routing Score",
                    min_value=0.0,
                    max_value=0.5,
                    value=0.20,
                    step=0.05,
                    key=f"{key_prefix}_ml_blend",
                )
            elif active_ml is not None:
                st.caption("Programmatic ML prediction hook active.")
            else:
                st.caption("Hook ready: pass predictions DataFrame or upload CSV with Station ID.")

    if active_ml is not None:
        try:
            enriched_df = attach_ml_predictions(
                enriched_df,
                predictions=active_ml,
                prediction_col=active_ml_col,
                blend_weight=active_blend,
            )
        except Exception as exc:
            st.warning(f"External ML merge skipped: {exc}")

    # Inject Doom + EV Background CSS and Layer Markup
    css_block, bg_markup = build_background_css_and_markup(active_bg)
    st.markdown(css_block + bg_markup, unsafe_allow_html=True)

    # Interactive Telemetry Filters
    all_operators = sorted(enriched_df["Station Operator"].dropna().unique().tolist())
    all_chargers = sorted(enriched_df["Charger Type"].dropna().unique().tolist())
    all_availabilities = ["24/7", "6:00-22:00", "9:00-18:00"]
    all_cities = sorted(enriched_df["City"].dropna().unique().tolist())
    min_dist = float(enriched_df["Distance to City (km)"].min())
    max_dist = float(enriched_df["Distance to City (km)"].max())
    min_cost = float(enriched_df["Cost (USD/kWh)"].min())
    max_cost_data = float(enriched_df["Cost (USD/kWh)"].max())

    with filter_host:
        st.markdown("### Grid & Routing Filters")
        selected_cities = st.multiselect(
            "City / Sector",
            options=all_cities,
            default=[],
            placeholder="All 15 Cities + Grid",
            key=f"{key_prefix}_cities",
        )
        selected_operators = st.multiselect(
            "Station Operator",
            options=all_operators,
            default=[],
            placeholder="All Operators",
            key=f"{key_prefix}_operators",
        )
        selected_chargers = st.multiselect(
            "Charger Type",
            options=all_chargers,
            default=[],
            placeholder="All Charger Types",
            key=f"{key_prefix}_chargers",
        )
        selected_connectors = st.multiselect(
            "Connector Types",
            options=list(ALL_CONNECTORS),
            default=[],
            placeholder="CCS, Type 2, CHAdeMO, Tesla",
            key=f"{key_prefix}_connectors",
        )
        selected_avail = st.multiselect(
            "Availability",
            options=all_availabilities,
            default=[],
            placeholder="All Operating Windows",
            key=f"{key_prefix}_availability",
        )
        renewable_choice = st.radio(
            "Renewable Energy Source",
            options=["All", "Yes", "No"],
            horizontal=True,
            key=f"{key_prefix}_renewable",
        )
        perimeter_band = st.selectbox(
            "Perimeter Band",
            options=["All", *PERIMETER_BANDS],
            index=0,
            key=f"{key_prefix}_perimeter",
        )
        dist_range = st.slider(
            "Distance to City (km)",
            min_value=round(min_dist, 1),
            max_value=round(max_dist, 1),
            value=(round(min_dist, 1), round(max_dist, 1)),
            step=0.5,
            key=f"{key_prefix}_dist_range",
        )
        max_cost_filter = st.slider(
            "Max Cost (USD/kWh)",
            min_value=round(min_cost, 2),
            max_value=round(max_cost_data, 2),
            value=round(max_cost_data, 2),
            step=0.01,
            key=f"{key_prefix}_max_cost",
        )
        exclude_anomalies = st.checkbox(
            "Exclude Random Grid Anomalies (500)",
            value=False,
            key=f"{key_prefix}_excl_anom",
        )
        fragile_only = st.checkbox(
            "Fragile Nodes Only",
            value=False,
            key=f"{key_prefix}_fragile_only",
        )

    filters = StationFilterParams(
        operators=selected_operators,
        charger_types=selected_chargers,
        connectors=selected_connectors,
        availabilities=selected_avail,
        renewable_only=renewable_choice,
        cities=selected_cities,
        perimeter_band=perimeter_band,
        distance_range_km=dist_range,
        max_cost_usd=max_cost_filter,
        exclude_anomalies=exclude_anomalies,
        fragile_only=fragile_only,
    )
    filtered_df = apply_station_filters(enriched_df, filters)
    kpis = compute_kpis(filtered_df)
    pal = resolve_palette(active_mode)

    # --- Top Command Header ---
    filter_summary = _format_filter_summary(len(filtered_df), len(enriched_df), filters)
    st.markdown(
        f'<div class="doom-command-header">'
        f'<h1 class="doom-title">DOOMSDAY EV CHARGING DEMAND &amp; SURVIVAL ROUTING COMMAND</h1>'
        f'<p class="doom-subtitle">TRIGON 2.0 Datathon Telemetry &bull; Congestion Stress-Test, Collapse Risk &amp; Smart Evacuation Triage (5,000 Stations)</p>'
        f'<div><span class="doom-status-pill">{pal["status_code"]}</span>'
        f'<span class="doom-filter-summary">{filter_summary}</span></div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # --- KPI Cards ---
    _render_kpi_cards(kpis)
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    if filtered_df.empty:
        st.warning("No charging stations match the active filters. Relax one or more filter controls.")
        return filtered_df

    # --- Interactive Map & Telemetry Charts ---
    map_col, stampede_col = st.columns([1.45, 1.0], gap="medium")
    with map_col:
        hdr_l, hdr_r = st.columns([1.3, 1.0])
        with hdr_l:
            st.markdown(
                "<div class='doom-section-title'>Live Station Telemetry Map (Sized by kW)</div>",
                unsafe_allow_html=True,
            )
        with hdr_r:
            map_color_by = st.radio(
                "Map Color Metric",
                options=["Smart Routing Score", "Users Per Spot"],
                horizontal=True,
                label_visibility="collapsed",
                key=f"{key_prefix}_map_color",
            )
        deck = build_station_map(filtered_df, color_by=map_color_by)
        st.pydeck_chart(deck, use_container_width=True, height=340)

    with stampede_col:
        st.markdown(
            "<div class='doom-section-title'>Operator Stampede &amp; Congestion Pressure</div>",
            unsafe_allow_html=True,
        )
        st.altair_chart(build_operator_stampede_chart(filtered_df), use_container_width=True)

    chart_l, chart_r = st.columns(2, gap="medium")
    with chart_l:
        st.markdown(
            "<div class='doom-section-title'>Charging Capacity &amp; Cost vs. Daily Usage</div>",
            unsafe_allow_html=True,
        )
        st.altair_chart(build_capacity_cost_usage_chart(filtered_df), use_container_width=True)

    with chart_r:
        st.markdown(
            "<div class='doom-section-title'>Maintenance Cadence vs. Rating &amp; Collapse Risk</div>",
            unsafe_allow_html=True,
        )
        st.altair_chart(build_maintenance_reliability_chart(filtered_df), use_container_width=True)

    # --- Priority Routing Table ---
    st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
    tbl_hdr_l, tbl_hdr_r = st.columns([1.45, 1.1])
    with tbl_hdr_l:
        st.markdown(
            "<div class='doom-section-title'>Priority Survival Routing Table (Ranked Stations)</div>",
            unsafe_allow_html=True,
        )
    with tbl_hdr_r:
        sort_choice = st.selectbox(
            "Rank By",
            options=[
                "Smart Routing Score (Best First)",
                "Collapse Risk Score (Highest First)",
                "Users Per Spot (Highest Stampede)",
                "Charging Capacity (kW) (Fastest First)",
            ],
            label_visibility="collapsed",
            key=f"{key_prefix}_table_sort",
        )

    sort_map = {
        "Smart Routing Score (Best First)": ("Smart Routing Score", False),
        "Collapse Risk Score (Highest First)": ("Collapse Risk Score", False),
        "Users Per Spot (Highest Stampede)": ("Users Per Spot", False),
        "Charging Capacity (kW) (Fastest First)": ("Charging Capacity (kW)", False),
    }
    sort_col, sort_asc = sort_map[sort_choice]
    ranked_df = filtered_df.sort_values(by=sort_col, ascending=sort_asc).reset_index(drop=True)

    display_cols = [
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
    ]
    if ranked_df["Has ML Prediction"].any():
        display_cols.append("ML Prediction")

    table_view = ranked_df[display_cols].rename(columns={"Station Operator": "Operator"})
    st.dataframe(
        table_view,
        use_container_width=True,
        hide_index=True,
        height=360,
        column_config={
            "Cost (USD/kWh)": st.column_config.NumberColumn(format="$%.2f"),
            "Charging Capacity (kW)": st.column_config.NumberColumn(format="%d kW"),
            "Users Per Spot": st.column_config.NumberColumn(format="%.2f"),
            "Smart Routing Score": st.column_config.ProgressColumn(
                min_value=0,
                max_value=100,
                format="%.1f",
            ),
            "Collapse Risk Score": st.column_config.ProgressColumn(
                min_value=0,
                max_value=100,
                format="%.1f",
            ),
        },
    )

    st.download_button(
        "Download Ranked Priority Stations (CSV)",
        data=table_view.to_csv(index=False).encode("utf-8"),
        file_name="doomsday_priority_routing_stations.csv",
        mime="text/csv",
        key=f"{key_prefix}_dl_csv",
    )

    return ranked_df
