"""BEDROCK simulator. Stations are real rows of the CSV; drivers are SIMULATED."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config

KM_PER_DEG = 111.32  # km in one degree of latitude


# ---------- piece 1: load stations ----------
def load_stations():
    """Read the raw CSV, keep real-city rows, rename to the team's column names."""
    name = "detailed_ev_charging_stations.csv"
    path = ROOT / "data" / name
    if not path.exists():
        path = ROOT / name
    df = pd.read_csv(path)
    df = df[~df["Address"].str.contains(r"Random Rd|City \d+", regex=True)]
    df = df.rename(columns={
        "Station ID": "station_id", "Latitude": "lat", "Longitude": "lon",
        "Charging Capacity (kW)": "kw", "Parking Spots": "spots",
        "Availability": "open_hours", "Usage Stats (avg users/day)": "usage",
        "Maintenance Frequency": "maintenance", "Installation Year": "install_year",
    })
    df["city"] = df["Address"].str.split(",").str[-1].str.strip()
    return df.reset_index(drop=True)


# ---------- piece 2: flat map in km ----------
def to_xy(lat, lon, lat0, lon0):
    """Degrees -> km east (x) and north (y) of the point (lat0, lon0). Fine at city scale."""
    x = (np.asarray(lon) - lon0) * KM_PER_DEG * np.cos(np.radians(lat0))
    y = (np.asarray(lat) - lat0) * KM_PER_DEG
    return x, y


def to_latlon(x, y, lat0, lon0):
    lat = lat0 + y / KM_PER_DEG
    lon = lon0 + x / (KM_PER_DEG * np.cos(np.radians(lat0)))
    return lat, lon


# ---------- piece 3: simulated drivers ----------
def generate_drivers(stations, seed=0, surge=1.0):
    """stations = rows of ONE city. Same seed -> same drivers."""
    rng = np.random.default_rng(seed)
    lat0, lon0 = stations["lat"].mean(), stations["lon"].mean()
    sx, sy = to_xy(stations["lat"], stations["lon"], lat0, lon0)

    n = int(round(stations["usage"].sum() * config.ARRIVAL_SHARE * surge))
    x = rng.normal(0, sx.std() * config.DRIVER_SPREAD_FACTOR, n)
    y = rng.normal(0, sy.std() * config.DRIVER_SPREAD_FACTOR, n)
    lat, lon = to_latlon(x, y, lat0, lon0)

    return pd.DataFrame({
        "driver_id": np.arange(n), "lat": lat, "lon": lon,
        "battery_pct": rng.uniform(*config.BATTERY_PCT_RANGE, n),
    })
