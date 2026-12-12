"""All BEDROCK assumptions in one place. These are ASSUMPTIONS, not measurements."""

# --- demand ---
ARRIVAL_SHARE = 0.15          # share of a city's daily users who need charge in one rush window
DRIVER_SPREAD_FACTOR = 1.0    # driver scatter relative to station scatter (1.0 = same)
BATTERY_PCT_RANGE = (3, 30)   # battery % of a driver looking for a charger (uniform)

# --- driving ---
KM_PER_BATTERY_PCT = 3.0      # about 300 km on a full battery
ROAD_DETOUR_FACTOR = 1.3      # road distance = straight line x this (we have no road data)

# --- station capacity ---
RUSH_WINDOW_MIN = 120         # length of the one rush window we simulate
RUSH_START_HOUR = 17          # decides which stations are open
SESSION_MIN = 45              # minutes one car occupies a spot
MAX_WAIT_MIN = 60             # a driver facing a longer wait gives up = stranded

# --- disasters ---
FAIL_PROB_BY_MAINTENANCE = {"Monthly": 0.03, "Quarterly": 0.07, "Annually": 0.12}
FAIL_PROB_PER_YEAR_AGE = 0.04 # each year of age raises failure probability by 4% (relative)
CURRENT_YEAR = 2026
BLACKOUT_RADIUS_KM = 5.0      # every station inside this circle fails
EVAC_SHIFT_KM = 6.0           # drivers move this far in one escape direction
EVAC_SURGE = 1.5              # demand multiplier during evacuation

# --- cascade ---
CASCADE_THRESHOLD = 1.2       # station trips if arrivals > threshold x slots
CASCADE_MAX_ROUNDS = 5
