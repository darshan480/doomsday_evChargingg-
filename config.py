"""All BEDROCK assumptions, paths, and settings in one place.

Every demand, driving, failure, cascade, and routing assumption below is SIMULATED
(not measured from live charger telemetry).
"""

from pathlib import Path
import os
from dotenv import load_dotenv

# --- paths ---
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env.local")
load_dotenv(BASE_DIR / ".env")

# Locate raw CSV without ever editing the original file
_RAW_CANDIDATES = [
    BASE_DIR / "detailed_ev_charging_stations.csv",
    BASE_DIR / "detailed_ev_charging_stations (1).csv",
]
RAW_CSV_PATH = next((p for p in _RAW_CANDIDATES if p.exists()), _RAW_CANDIDATES[0])

DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CHARTS_DIR = ARTIFACTS_DIR / "charts"
CLEANED_CSV_PATH = DATA_DIR / "cleaned_ev_charging_stations.csv"
CITY_STATIONS_CSV_PATH = DATA_DIR / "city_ev_charging_stations.csv"
SIM_TRAINING_CSV_PATH = DATA_DIR / "sim_wait_training.csv"
WAIT_MODEL_PATH = ARTIFACTS_DIR / "wait_rf_model.joblib"
WAIT_METRICS_PATH = ARTIFACTS_DIR / "wait_model_metrics.json"
EDA_SUMMARY_PATH = ARTIFACTS_DIR / "eda_summary.json"

# --- demand (SIMULATED) ---
ARRIVAL_SHARE = 0.15          # SIMULATED: share of a city's daily users who need charge in one rush window
DRIVER_SPREAD_FACTOR = 1.0    # SIMULATED: driver scatter relative to station scatter (1.0 = same)
BATTERY_PCT_RANGE = (3, 30)   # SIMULATED: battery % of a driver looking for a charger (uniform)

# --- driving (SIMULATED) ---
KM_PER_BATTERY_PCT = 3.0      # SIMULATED: about 300 km on a full battery (Range = battery% x 3 km)
ROAD_DETOUR_FACTOR = 1.3      # SIMULATED: road distance = straight line x this (we have no road data)
AVG_CITY_SPEED_KMH = 25.0     # SIMULATED: assumed urban driving speed for travel-time estimates

# --- station capacity (SIMULATED) ---
RUSH_WINDOW_MIN = 120         # SIMULATED: length of the one rush window we simulate
RUSH_START_HOUR = 17          # SIMULATED: 17:00 start hour; decides which stations are open
SESSION_MIN = 45              # SIMULATED: minutes one car occupies a spot
MAX_WAIT_MIN = 60             # SIMULATED: a driver facing a longer wait gives up = stranded

# --- disasters (SIMULATED) ---
FAIL_PROB_BY_MAINTENANCE = {"Monthly": 0.03, "Quarterly": 0.07, "Annually": 0.12}  # SIMULATED base fail prob
FAIL_PROB_PER_YEAR_AGE = 0.04 # SIMULATED: each year of age raises failure probability by 4% (relative)
CURRENT_YEAR = 2026           # reference year for computing station age
BLACKOUT_RADIUS_KM = 5.0      # SIMULATED: every station inside this circle fails
EVAC_SHIFT_KM = 6.0           # SIMULATED: drivers move this far in one escape direction
EVAC_SURGE = 1.5              # SIMULATED: demand multiplier during evacuation

# --- cascade (SIMULATED) ---
ENABLE_OVERLOAD_CASCADE = False # SIMULATED: off by default so nearest matches no-trip baseline; toggleable
CASCADE_THRESHOLD = 1.2         # SIMULATED: station trips if arrivals > threshold x slots (when cascade enabled)
CASCADE_MAX_ROUNDS = 5          # SIMULATED: max cascading overload rounds when cascade enabled

# --- route agent & reliability (SIMULATED / heuristic assumptions) ---
ASSUMED_BATTERY_KWH = 50.0    # SIMULATED: assumed EV pack size for charge-time and cost calculation
TARGET_SOC_PCT = 80.0         # SIMULATED: target state of charge when estimating charging session
MAX_VEHICLE_CHARGE_KW = 100.0 # SIMULATED: assumed vehicle charge-rate cap (speed = min(station_kW, 100))

RELIABILITY_AGE_WEIGHT = 40.0
RELIABILITY_MAX_AGE_YEARS = 16.0
MAINTENANCE_SCORES = {"Monthly": 1.0, "Quarterly": 0.6, "Annually": 0.2}
RELIABILITY_MAINT_WEIGHT = 40.0
RELIABILITY_RATING_WEIGHT = 20.0
RATING_BASELINE = 3.0
RATING_SPAN = 2.0

# --- machine learning wait predictor ---
ML_HOLDOUT_CITIES = ["Mumbai", "Berlin", "Toronto"]
ML_ARRIVAL_SHARE_RANGE = (0.05, 0.20)
ML_NEIGHBOR_RADIUS_KM = 2.0
ML_RANDOM_STATE = 42

# --- Gemini chatbot (loaded from .env; never print keys) ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
CARTO_API_KEY = os.getenv("VITE_CARTO_API_KEY", "").strip()
