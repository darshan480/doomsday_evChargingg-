"""EVORA core configuration and path resolution."""

from pathlib import Path
import os
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(ROOT_DIR / ".env")

RAW_DATA_CANDIDATES = [
    ROOT_DIR / "data" / "detailed_ev_charging_stations.csv",
    ROOT_DIR / "detailed_ev_charging_stations.csv",
]
RAW_CSV_PATH = next((p for p in RAW_DATA_CANDIDATES if p.exists()), RAW_DATA_CANDIDATES[0])

DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = DATA_DIR / "reports"

CLEANED_STATIONS_PATH = PROCESSED_DIR / "stations_cleaned.csv"
MUMBAI_STATIONS_PATH = PROCESSED_DIR / "mumbai_demo_stations.csv"
QUALITY_REPORT_PATH = REPORTS_DIR / "data_quality_report.json"

ML_ARTIFACTS_DIR = ROOT_DIR / "backend" / "ml" / "artifacts"

# --- Routing & Battery Physics Assumptions (SIMULATED / CONFIGURABLE) ---
DEFAULT_CONSUMPTION_KWH_PER_100KM = 16.5
DEFAULT_BATTERY_CAPACITY_KWH = 55.0
DEFAULT_CHARGING_EFFICIENCY = 0.90        # 90% grid-to-battery efficiency
MAX_VEHICLE_POWER_KW = 120.0              # Vehicle onboard peak acceptance cap
ROAD_DETOUR_FALLBACK_FACTOR = 1.30        # Only used if external OSRM road-routing API fails
DEFAULT_URBAN_SPEED_KMH = 28.0
OSRM_BASE_URL = os.getenv("OSRM_BASE_URL", "https://router.project-osrm.org").rstrip("/")

# --- Simulation / Demand Assumptions (SIMULATED) ---
ARRIVAL_SHARE = 0.15
SESSION_MIN = 45.0
MAX_WAIT_MIN = 60.0
RUSH_WINDOW_MIN = 120.0
RUSH_START_HOUR = 17
CURRENT_YEAR = 2026
BLACKOUT_RADIUS_KM = 5.0
EVAC_SHIFT_KM = 6.0
EVAC_SURGE = 1.5
FAIL_PROB_BY_MAINTENANCE = {"Monthly": 0.03, "Quarterly": 0.07, "Annually": 0.12}
FAIL_PROB_PER_YEAR_AGE = 0.04

# --- Gemini / LLM config ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000").split(",")
    if origin.strip()
]
