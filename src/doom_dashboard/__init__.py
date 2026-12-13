"""Standalone, modular EV Charging Demand & Doomsday Survival Routing Dashboard package."""

from src.doom_dashboard.background import (
    DEFAULT_BACKGROUND_CONFIG,
    MODE_PALETTES,
    BackgroundConfig,
    build_background_css_and_markup,
    export_background_html,
    export_background_png,
)
from src.doom_dashboard.dashboard import render_doom_dashboard
from src.doom_dashboard.metrics import (
    ALL_CONNECTORS,
    CURRENT_YEAR,
    DEFAULT_DATA_PATH,
    PERIMETER_BANDS,
    REQUIRED_RAW_COLUMNS,
    StationFilterParams,
    apply_station_filters,
    attach_ml_predictions,
    compute_kpis,
    derive_station_metrics,
    load_and_enrich_stations,
    load_raw_stations,
)

__all__ = [
    "ALL_CONNECTORS",
    "BackgroundConfig",
    "CURRENT_YEAR",
    "DEFAULT_BACKGROUND_CONFIG",
    "DEFAULT_DATA_PATH",
    "MODE_PALETTES",
    "PERIMETER_BANDS",
    "REQUIRED_RAW_COLUMNS",
    "StationFilterParams",
    "apply_station_filters",
    "attach_ml_predictions",
    "build_background_css_and_markup",
    "compute_kpis",
    "derive_station_metrics",
    "export_background_html",
    "export_background_png",
    "load_and_enrich_stations",
    "load_raw_stations",
    "render_doom_dashboard",
]
