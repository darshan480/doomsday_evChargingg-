"""BEDROCK: EV Charging Demand & Routing Agent — Streamlit Web Application."""

import os
import streamlit as st

import config
from src.sim.simulator import _load_all_city_stations
from src.ui.views import (
    render_about_data_page,
    render_chat_page,
    render_emergency_page,
    render_find_charger_page,
    render_planner_page,
)

os.environ.setdefault("MPLCONFIGDIR", str(config.ARTIFACTS_DIR / ".mplconfig"))

st.set_page_config(
    page_title="BEDROCK — EV Charging & Disaster Routing",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ BEDROCK — EV Charging Demand & Disaster Routing Agent")
st.info(
    "All driver arrivals, battery levels, road distances (straight-line × 1.3), wait times, "
    "outages, and disaster impacts are SIMULATED from `config.py` assumptions."
)

cities = sorted(_load_all_city_stations()["city"].unique().tolist())

page = st.sidebar.radio(
    "Navigation",
    [
        "Find a Charger",
        "Emergency & Rerouting",
        "Chat Assistant",
        "Infrastructure Planner",
        "About the Data",
    ],
)

if page == "Find a Charger":
    render_find_charger_page(cities)
elif page == "Emergency & Rerouting":
    render_emergency_page(cities)
elif page == "Chat Assistant":
    render_chat_page(cities)
elif page == "Infrastructure Planner":
    render_planner_page(cities)
else:
    render_about_data_page()
