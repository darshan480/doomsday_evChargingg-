"""Modular Streamlit page renderers for Find a Charger, Emergency, and About the Data."""

import json
import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import config
from src.agents.emergency_agent import run_emergency_comparison
from src.agents.orchestrator import orchestrate_query
from src.agents.planner_agent import run_planner_analysis
from src.agents.route_agent import VALID_MODES, recommend_top_stations
from src.sim.simulator import VALID_SCENARIOS, get_city_stations


def _risk_color(badge: str) -> str:
    return {"Low": "green", "Medium": "orange", "High": "red"}.get(badge, "blue")


@st.cache_data(show_spinner=False)
def _cached_emergency_comparison(
    city: str, scenario: str, seed: int, broken_ids: tuple[str, ...]
) -> dict:
    return run_emergency_comparison(
        city=city,
        scenario=scenario,
        seed=seed,
        broken_station_ids=list(broken_ids),
        return_details=True,
    )


def render_chat_page(cities: list[str]) -> None:
    """Page 1: Chatbot (English or Hindi) with live Agent Trace panel."""
    st.header("Chat Assistant (English / हिंदी)")
    st.caption(
        "Uses Gemini function calling when GEMINI_API_KEY is configured in `.env`, "
        "with an automatic offline keyword/regex fallback. Never invents stations or numbers."
    )

    c1, c2 = st.columns([1, 1])
    with c1:
        language = st.radio("Language / भाषा", ["English", "Hindi"], horizontal=True, key="chat_lang")
    with c2:
        default_idx = cities.index("Mumbai") if "Mumbai" in cities else 0
        default_city = st.selectbox("Default City", cities, index=default_idx, key="chat_default_city")

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    sample_prompts = (
        [
            "Where can I charge fastest in Mumbai with 12% battery and CCS?",
            "What happens in a blackout in Berlin and how does BEDROCK reroute?",
            "Which stations in Toronto have high risk?",
            "Where should we build 3 new stations in Mumbai for blackout?",
        ]
        if language == "English"
        else [
            "मुंबई में 15% बैटरी पर सबसे सस्ता चार्जर कहाँ मिलेगा?",
            "मुंबई में ब्लैकआउट आपदा में क्या होगा और कैसे रीरूट करें?",
        ]
    )

    st.write("Quick examples:")
    btn_cols = st.columns(len(sample_prompts))
    queued_prompt = None
    for col, sp in zip(btn_cols, sample_prompts):
        if col.button(sp, use_container_width=True):
            queued_prompt = sp

    user_msg = st.chat_input("Ask about charging routes, disasters, wait times, or planning...")
    prompt = queued_prompt or user_msg

    if prompt:
        res = orchestrate_query(prompt, language=language, default_city=default_city)
        st.session_state["chat_history"].append({"user": prompt, "assistant": res})

    col_chat, col_trace = st.columns([1.45, 1.0])
    with col_chat:
        st.subheader("Conversation")
        if not st.session_state["chat_history"]:
            st.info("Ask a question or click one of the quick examples above.")
        for turn in st.session_state["chat_history"]:
            with st.chat_message("user"):
                st.write(turn["user"])
            with st.chat_message("assistant"):
                st.write(turn["assistant"]["reply"])
                eng = turn["assistant"]["engine"]
                if eng == "fallback" and turn["assistant"].get("fallback_reason"):
                    st.caption(f"Engine: offline fallback ({turn['assistant']['fallback_reason']})")
                else:
                    st.caption(f"Engine: {eng}")

    with col_trace:
        st.subheader("Agent Trace Panel")
        if st.session_state["chat_history"]:
            latest = st.session_state["chat_history"][-1]["assistant"]
            st.write(f"**Engine:** `{latest['engine']}` | **Language:** `{latest['language']}`")
            for idx, step in enumerate(latest.get("trace", []), 1):
                with st.expander(f"Step {idx}: {step['agent']}", expanded=True):
                    st.write(f"**Why:** {step['why']}")
                    st.json(step["inputs"])
        else:
            st.write("Agent routing details, extracted inputs, and tool justification appear here.")


def render_find_charger_page(cities: list[str]) -> None:
    """Page 2: Find a charger with interactive map click, top 3 recommendations, and reasons."""
    st.header("Find a Charger")
    st.caption(
        "Map lines are straight lines, not road routes. Wait times, speeds (25 km/h), and "
        "charging times (50 kWh battery to 80%, 100 kW cap) are SIMULATED assumptions."
    )

    col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4, col_ctrl5 = st.columns([1.2, 1.1, 1.0, 1.2, 0.9])
    with col_ctrl1:
        default_idx = cities.index("Mumbai") if "Mumbai" in cities else 0
        city = st.selectbox("City", cities, index=default_idx, key="finder_city")
    with col_ctrl2:
        battery_pct = st.slider("Battery %", min_value=3, max_value=95, value=15, key="finder_batt")
    with col_ctrl3:
        connector = st.selectbox(
            "Connector", ["Any", "CCS", "CHAdeMO", "Type 2", "Tesla"], key="finder_conn"
        )
    with col_ctrl4:
        mode = st.selectbox("Mode", list(VALID_MODES), key="finder_mode")
    with col_ctrl5:
        hour = st.number_input("Hour (0-23)", min_value=0, max_value=23, value=17, key="finder_hour")

    city_df = get_city_stations(city)
    centre_lat = float(city_df["Latitude"].mean())
    centre_lon = float(city_df["Longitude"].mean())

    # Reset location when city changes
    if st.session_state.get("finder_last_city") != city:
        st.session_state["finder_last_city"] = city
        st.session_state["finder_lat"] = centre_lat
        st.session_state["finder_lon"] = centre_lon

    loc_c1, loc_c2, loc_c3 = st.columns([1, 1, 1])
    with loc_c1:
        user_lat = st.number_input(
            "Your Latitude (or click map)",
            value=float(st.session_state.get("finder_lat", centre_lat)),
            format="%.5f",
            key="finder_lat_input",
        )
    with loc_c2:
        user_lon = st.number_input(
            "Your Longitude (or click map)",
            value=float(st.session_state.get("finder_lon", centre_lon)),
            format="%.5f",
            key="finder_lon_input",
        )
    with loc_c3:
        st.write("")
        st.write("")
        if st.button("Reset to City Centre", key="finder_reset_loc"):
            st.session_state["finder_lat"] = centre_lat
            st.session_state["finder_lon"] = centre_lon
            st.rerun()

    st.session_state["finder_lat"] = user_lat
    st.session_state["finder_lon"] = user_lon

    result = recommend_top_stations(
        city=city,
        user_lat=user_lat,
        user_lon=user_lon,
        battery_pct=float(battery_pct),
        connector=connector,
        mode=mode,
        hour=int(hour),
        top_k=3,
    )

    m = folium.Map(location=[user_lat, user_lon], zoom_start=12, tiles="CartoDB positron")
    folium.Marker(
        [user_lat, user_lon],
        popup=f"Your Location ({battery_pct}% battery, ~{result['range_km']} km range)",
        tooltip="You (click anywhere on map to move)",
        icon=folium.Icon(color="black", icon="car", prefix="fa"),
    ).add_to(m)

    # Background sample of city stations
    for _, row in city_df.iterrows():
        folium.CircleMarker(
            location=[row["Latitude"], row["Longitude"]],
            radius=3,
            color="#94a3b8",
            fill=True,
            fill_opacity=0.45,
            tooltip=f"{row['Station ID']} ({row['Charging Capacity (kW)']} kW)",
        ).add_to(m)

    recs = result.get("recommendations", [])
    rank_colors = ["green", "blue", "purple"]
    for idx, rec in enumerate(recs):
        c = rank_colors[idx] if idx < len(rank_colors) else "blue"
        folium.PolyLine(
            locations=[[user_lat, user_lon], [rec["Latitude"], rec["Longitude"]]],
            color=c,
            weight=3,
            dash_array="6",
            tooltip="Straight-line connection (not road route)",
        ).add_to(m)
        folium.Marker(
            location=[rec["Latitude"], rec["Longitude"]],
            popup=(
                f"#{idx+1} {rec['Station ID']}<br>"
                f"Total: {rec['total_min']}m | Cost: ${rec['estimated_cost_usd']:.2f}<br>"
                f"SIMULATED Wait: {rec['predicted_wait_min']}m | Risk: {rec['risk_badge']}"
            ),
            tooltip=f"#{idx+1} {rec['Station ID']} ({rec['road_km']} km)",
            icon=folium.Icon(color=c, icon="bolt", prefix="fa"),
        ).add_to(m)

    map_data = st_folium(m, height=420, use_container_width=True, key="finder_map")
    if map_data and map_data.get("last_clicked"):
        clicked_lat = float(map_data["last_clicked"]["lat"])
        clicked_lon = float(map_data["last_clicked"]["lng"])
        if abs(clicked_lat - user_lat) > 1e-5 or abs(clicked_lon - user_lon) > 1e-5:
            st.session_state["finder_lat"] = clicked_lat
            st.session_state["finder_lon"] = clicked_lon
            st.rerun()

    st.info(
        f"Mode: **{mode}** | Range: **{result['range_km']} km** | "
        f"Eligible stations in range: **{result.get('eligible_count', 0)}**"
    )

    if not recs:
        st.warning(result.get("message", "No compatible stations found in range."))
        if result.get("nearest_compatible_road_km") is not None:
            st.write(
                f"Nearest working compatible station is **{result['nearest_compatible_road_km']} km** "
                f"(road est.) away, beyond your {result['range_km']} km range."
            )
        return

    cols = st.columns(len(recs))
    for idx, (col, rec) in enumerate(zip(cols, recs), 1):
        with col:
            st.subheader(f"#{idx} {rec['Station ID']}")
            st.caption(rec["Address"])
            st.metric("Total Time (SIMULATED)", f"{rec['total_min']} min")
            st.write(
                f"- **Drive:** {rec['road_km']} km (~{rec['drive_min']} min)\n"
                f"- **Wait (SIMULATED):** {rec['predicted_wait_min']} min\n"
                f"- **Charge:** {rec['charge_min']} min ({rec['kwh_added']} kWh @ {int(rec['effective_kw'])} kW)\n"
                f"- **Est. Cost:** ${rec['estimated_cost_usd']:.2f} (${rec['Cost (USD/kWh)']:.2f}/kWh)\n"
                f"- **Reliability:** {rec['reliability_score']:.0f}/100 (**{rec['risk_badge']}** risk)\n"
                f"- **Renewable:** {rec['Renewable Energy Source']} | **Connectors:** {rec['Connector Types']}"
            )
            st.success(rec["reason"])


def render_emergency_page(cities: list[str]) -> None:
    """Page 3: Disaster simulation, broken station reporting, and nearest vs BEDROCK comparison."""
    st.header("Emergency & Disaster Rerouting (SIMULATED)")
    st.caption(
        "All failure events, driver arrivals, waits, and stranding counts are SIMULATED. "
        "Both Nearest and BEDROCK face the exact same seed-deterministic failures."
    )

    c1, c2, c3 = st.columns([1.2, 1.2, 0.8])
    with c1:
        default_idx = cities.index("Mumbai") if "Mumbai" in cities else 0
        city = st.selectbox("City", cities, index=default_idx, key="emerg_city")
    with c2:
        scenario = st.selectbox("Disaster Scenario", list(VALID_SCENARIOS), index=1, key="emerg_scenario")
    with c3:
        seed = st.number_input("Seed", min_value=0, max_value=999, value=0, step=1, key="emerg_seed")

    city_df = get_city_stations(city)
    station_ids = city_df["Station ID"].tolist()
    broken_ids = st.multiselect(
        "Report additional broken station(s) to force outage & reroute:",
        options=station_ids,
        default=[],
        key="emerg_broken",
    )

    comp = _cached_emergency_comparison(
        city=city,
        scenario=scenario,
        seed=int(seed),
        broken_ids=tuple(sorted(broken_ids)),
    )
    near = comp["nearest"]
    bed = comp["bedrock"]

    st.subheader(
        f"Nearest vs BEDROCK in {city} — `{scenario}` (SIMULATED, {near['n_drivers']} drivers, {near['n_failed']} failed stations)"
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Nearest Stranded % (SIMULATED)",
        f"{near['stranded_pct']:.1f}%",
    )
    m2.metric(
        "BEDROCK Stranded % (SIMULATED)",
        f"{bed['stranded_pct']:.1f}%",
        delta=f"{bed['stranded_pct'] - near['stranded_pct']:+.1f} pp",
        delta_color="inverse",
    )
    m3.metric(
        "Drivers Rescued by BEDROCK (SIMULATED)",
        f"{comp['drivers_rescued_estimate']}",
    )
    m4.metric(
        "Avg Wait: Nearest vs BEDROCK",
        f"{near['avg_wait_min']:.1f}m vs {bed['avg_wait_min']:.1f}m",
    )

    comp_df = pd.DataFrame(
        [
            {
                "Policy": "Nearest (Baseline)",
                "Stranded % (SIMULATED)": near["stranded_pct"],
                "Avg Wait min (SIMULATED)": near["avg_wait_min"],
                "P95 Wait min (SIMULATED)": near["p95_wait_min"],
                "Failed Stations": near["n_failed"],
                "Drivers": near["n_drivers"],
            },
            {
                "Policy": "BEDROCK (Capacity-Aware)",
                "Stranded % (SIMULATED)": bed["stranded_pct"],
                "Avg Wait min (SIMULATED)": bed["avg_wait_min"],
                "P95 Wait min (SIMULATED)": bed["p95_wait_min"],
                "Failed Stations": bed["n_failed"],
                "Drivers": bed["n_drivers"],
            },
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # Map showing failed stations in RED and working stations under BEDROCK
    st_df = bed["stations_df"]
    dr_near = near["drivers_df"]
    dr_bed = bed["drivers_df"]

    centre_lat = float(city_df["Latitude"].mean())
    centre_lon = float(city_df["Longitude"].mean())
    em_map = folium.Map(location=[centre_lat, centre_lon], zoom_start=11, tiles="CartoDB positron")

    for _, row in st_df.iterrows():
        if row["failed"]:
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=6,
                color="#dc2626",
                fill=True,
                fill_color="#ef4444",
                fill_opacity=0.9,
                tooltip=f"FAILED: {row['station_id']}",
            ).add_to(em_map)
        elif not row["open_at_start"]:
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=4,
                color="#64748b",
                fill=True,
                fill_opacity=0.5,
                tooltip=f"CLOSED at 17:00: {row['station_id']}",
            ).add_to(em_map)
        else:
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=4,
                color="#16a34a",
                fill=True,
                fill_color="#22c55e",
                fill_opacity=0.75,
                tooltip=f"WORKING: {row['station_id']} (BEDROCK load: {int(row['load'])}/{int(row['slots'])} slots)",
            ).add_to(em_map)

    # Plot up to 150 stranded drivers under Nearest vs BEDROCK for clarity
    show_layer = st.radio(
        "Overlay stranded driver sample (SIMULATED):",
        ["Stranded under Nearest (orange)", "Stranded under BEDROCK (purple)", "None"],
        horizontal=True,
        key="emerg_overlay",
    )
    if show_layer.startswith("Stranded under Nearest"):
        stranded_pts = dr_near[dr_near["status"] != "served"].head(150)
        for _, drow in stranded_pts.iterrows():
            folium.CircleMarker(
                location=[drow["lat"], drow["lon"]],
                radius=3,
                color="#f97316",
                fill=True,
                fill_opacity=0.8,
                tooltip=f"Stranded driver (Nearest) | batt {drow['battery_pct']}%",
            ).add_to(em_map)
    elif show_layer.startswith("Stranded under BEDROCK"):
        stranded_pts = dr_bed[dr_bed["status"] != "served"].head(150)
        for _, drow in stranded_pts.iterrows():
            folium.CircleMarker(
                location=[drow["lat"], drow["lon"]],
                radius=3,
                color="#9333ea",
                fill=True,
                fill_opacity=0.8,
                tooltip=f"Stranded driver (BEDROCK) | batt {drow['battery_pct']}%",
            ).add_to(em_map)

    st_folium(em_map, height=440, use_container_width=True, key="emerg_map")
    st.caption("Legend: Red = Failed stations | Green = Working open stations | Gray = Closed at 17:00 | Map lines/markers are straight-line geographic coordinates.")


@st.cache_data(show_spinner=False)
def _cached_planner_analysis(city: str, k_new: int, scenario: str, seed: int, new_spots: int) -> dict:
    return run_planner_analysis(
        city=city, k_new=k_new, scenario=scenario, seed=seed, new_spots=new_spots
    )


def render_planner_page(cities: list[str]) -> None:
    """Page 4: Doom risk ranking, KMeans new station siting, and measured before/after simulation."""
    st.header("Infrastructure Planner (SIMULATED)")
    st.caption(
        "Doom score = extra stranded drivers if that station fails. New sites are clustered via KMeans "
        "on unserved drivers, then re-simulated to measure the exact improvement."
    )

    c1, c2, c3, c4 = st.columns([1.2, 1.2, 0.9, 0.9])
    with c1:
        default_idx = cities.index("Mumbai") if "Mumbai" in cities else 0
        city = st.selectbox("City", cities, index=default_idx, key="plan_city")
    with c2:
        scenario = st.selectbox("Stress Scenario", list(VALID_SCENARIOS), index=4, key="plan_scenario")
    with c3:
        k_new = st.slider("New Stations (k)", min_value=1, max_value=10, value=5, key="plan_k")
    with c4:
        new_spots = st.slider("Spots per New Site", min_value=4, max_value=16, value=8, key="plan_spots")

    plan = _cached_planner_analysis(city=city, k_new=int(k_new), scenario=scenario, seed=0, new_spots=int(new_spots))
    imp = plan["improvement"]

    st.subheader("Measured Re-Simulation Improvement (SIMULATED)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Nearest Stranded %",
        f"{imp['after_stranded_pct']:.1f}%",
        delta=f"{imp['stranded_delta_pp']:+.1f} pp (from {imp['before_stranded_pct']:.1f}%)",
        delta_color="inverse",
    )
    m2.metric(
        "BEDROCK Stranded %",
        f"{imp['bedrock_after_stranded_pct']:.1f}%",
        delta=f"{imp['bedrock_delta_pp']:+.1f} pp (from {imp['bedrock_before_stranded_pct']:.1f}%)",
        delta_color="inverse",
    )
    m3.metric("Drivers Helped (Nearest)", f"{imp['drivers_rescued_nearest']}")
    m4.metric("Drivers Helped (BEDROCK)", f"{imp['drivers_rescued_bedrock']}")

    col_left, col_right = st.columns([1.15, 1.0])
    with col_left:
        st.subheader(f"Map: Critical Stations & {plan['k_new']} Proposed Sites ({plan['cluster_source']})")
        city_df = get_city_stations(city)
        p_map = folium.Map(
            location=[float(city_df["Latitude"].mean()), float(city_df["Longitude"].mean())],
            zoom_start=11,
            tiles="CartoDB positron",
        )
        for pt in plan.get("unserved_points_sample", []):
            folium.CircleMarker(
                location=[pt["lat"], pt["lon"]],
                radius=3,
                color="#f97316",
                fill=True,
                fill_opacity=0.55,
                tooltip=f"Unserved driver (batt {pt['battery_pct']}%)",
            ).add_to(p_map)
        for d in plan["top_critical_stations"][:5]:
            folium.Marker(
                location=[d["lat"], d["lon"]],
                popup=f"Critical: {d['station_id']}<br>Doom score: +{d['extra_stranded_drivers']} extra stranded",
                tooltip=f"Critical #{d['station_id']} (+{d['extra_stranded_drivers']} stranded)",
                icon=folium.Icon(color="red", icon="exclamation-triangle", prefix="fa"),
            ).add_to(p_map)
        for s in plan["suggested_sites"]:
            folium.Marker(
                location=[s["lat"], s["lon"]],
                popup=f"Proposed {s['site_id']}<br>{s['spots']} spots, {s['kw']} kW<br>Cluster: {s['unserved_cluster_drivers']} unserved drivers",
                tooltip=f"Proposed {s['site_id']} ({s['unserved_cluster_drivers']} drivers)",
                icon=folium.Icon(color="green", icon="plus", prefix="fa"),
            ).add_to(p_map)
        st_folium(p_map, height=420, use_container_width=True, key="planner_map")
        st.caption("Red = Top 5 critical stations (highest doom score) | Green = Proposed KMeans sites | Orange = Unserved driver clusters (SIMULATED).")

    with col_right:
        st.subheader("Top Critical Stations (Doom Score)")
        doom_df = pd.DataFrame(plan["top_critical_stations"])[
            ["station_id", "extra_stranded_drivers", "spots", "current_load", "risk_badge"]
        ]
        doom_df.columns = ["Station ID", "Doom (+Stranded)", "Spots", "Load", "Risk"]
        st.dataframe(doom_df, use_container_width=True, hide_index=True)

        st.subheader("Suggested New Sites (KMeans)")
        sites_df = pd.DataFrame(plan["suggested_sites"])[
            ["site_id", "lat", "lon", "spots", "kw", "unserved_cluster_drivers"]
        ]
        sites_df.columns = ["Site ID", "Lat", "Lon", "Spots", "kW", "Cluster Drivers"]
        st.dataframe(sites_df, use_container_width=True, hide_index=True)


def render_about_data_page() -> None:
    """Page 5: EDA charts, ML wait model metrics, config assumptions, and limitations."""
    st.header("About the Data, Model & Assumptions")
    st.warning(
        "Transparency notice: The dataset contains static station metadata (5,000 rows, 17 columns). "
        "It has NO timestamps, session logs, real wait times, outages, or road networks. "
        "Every wait time, failure event, and stranding percentage is SIMULATED."
    )

    if config.EDA_SUMMARY_PATH.exists():
        with open(config.EDA_SUMMARY_PATH, "r", encoding="utf-8") as f:
            eda = json.load(f)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Rows", f"{eda['total_rows']:,}")
        c2.metric("Real-City Rows", f"{eda['real_city_rows']:,} (15 cities)")
        c3.metric("Excluded 'Random Rd'", f"{eda['fake_city_rows']:,}")
        c4.metric("AC >22 kW Flagged", f"{eda['ac_above_22kw_rows']:,}")

        st.write(
            f"- **Usage Stats unpredictability check:** values 10–100 (nearly uniform), "
            f"5-fold Random Forest R² = `{eda['usage_check']['rf_5fold_r2_scores']}` "
            f"(mean **{eda['usage_check']['rf_5fold_r2_mean']}**), so we do NOT train a usage predictor."
        )

    if config.WAIT_METRICS_PATH.exists():
        with open(config.WAIT_METRICS_PATH, "r", encoding="utf-8") as f:
            wm = json.load(f)
        st.subheader("Wait-Time Predictor (Learns Our SIMULATION, Not Real Waits)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Holdout Cities", ", ".join(wm["holdout_cities"]))
        m2.metric("Test MAE (SIMULATED)", f"{wm['test_mae_min']:.2f} min")
        m3.metric("Mean-Guess Baseline MAE", f"{wm['baseline_mean_guess_mae_min']:.2f} min")
        m4.metric("Test R²", f"{wm['test_r2']:.3f}")
        st.caption(wm["note"])

    st.subheader("Exploratory Data Analysis Charts")
    chart_files = sorted(config.CHARTS_DIR.glob("*.png")) if config.CHARTS_DIR.exists() else []
    for i in range(0, len(chart_files), 2):
        cols = st.columns(2)
        for col, path in zip(cols, chart_files[i : i + 2]):
            col.image(str(path), caption=path.name, use_container_width=True)

    st.subheader("Simulation & Routing Assumptions (from config.py)")
    assumptions = {
        "ARRIVAL_SHARE (SIMULATED)": config.ARRIVAL_SHARE,
        "BATTERY_PCT_RANGE (SIMULATED)": str(config.BATTERY_PCT_RANGE),
        "KM_PER_BATTERY_PCT (SIMULATED)": config.KM_PER_BATTERY_PCT,
        "ROAD_DETOUR_FACTOR (SIMULATED)": config.ROAD_DETOUR_FACTOR,
        "AVG_CITY_SPEED_KMH (SIMULATED)": config.AVG_CITY_SPEED_KMH,
        "RUSH_WINDOW_MIN / SESSION_MIN / MAX_WAIT_MIN": f"{config.RUSH_WINDOW_MIN} / {config.SESSION_MIN} / {config.MAX_WAIT_MIN}",
        "BLACKOUT_RADIUS_KM (SIMULATED)": config.BLACKOUT_RADIUS_KM,
        "EVAC_SHIFT_KM / EVAC_SURGE (SIMULATED)": f"{config.EVAC_SHIFT_KM} km / x{config.EVAC_SURGE}",
        "ASSUMED_BATTERY_KWH / TARGET_SOC_PCT / MAX_VEHICLE_CHARGE_KW": f"{config.ASSUMED_BATTERY_KWH} kWh / {config.TARGET_SOC_PCT}% / {config.MAX_VEHICLE_CHARGE_KW} kW",
    }
    st.table(pd.DataFrame(list(assumptions.items()), columns=["Assumption", "Value"]))
