"""Standalone launcher for the Doomsday EV Charging Demand & Survival Routing Dashboard."""

import os
import streamlit as st

from src.doom_dashboard import render_doom_dashboard

os.environ.setdefault("MPLCONFIGDIR", "artifacts/.mplconfig")

st.set_page_config(
    page_title="DOOMSDAY EV Command — Survival Routing Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

render_doom_dashboard()
