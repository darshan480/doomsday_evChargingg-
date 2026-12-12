import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial import cKDTree
import config
from src.sim import load_stations, generate_drivers, to_xy, to_latlon

s = load_stations()
assert len(s) == 4500 and s.city.nunique() == 15
print("OK piece 1: stations", len(s), "cities", s.city.nunique())

x, y = to_xy(19.1, 72.9, 19.0, 72.8)
lat, lon = to_latlon(x, y, 19.0, 72.8)
assert np.isclose(lat, 19.1) and np.isclose(lon, 72.9)
print(f"OK piece 2: 0.1 deg east, north = {x:.1f} km, {y:.1f} km")

m = s[s.city == "Mumbai"]
d = generate_drivers(m, seed=0)
assert len(d) == round(m.usage.sum() * config.ARRIVAL_SHARE)
assert d.equals(generate_drivers(m, seed=0)) and not d.equals(generate_drivers(m, seed=1))
assert d.battery_pct.between(*config.BATTERY_PCT_RANGE).all()
print("OK piece 3: Mumbai stations", len(m), "drivers", len(d))

# reality check: can range alone strand anyone?
lat0, lon0 = m.lat.mean(), m.lon.mean()
tree = cKDTree(np.column_stack(to_xy(m.lat, m.lon, lat0, lon0)))
dist, idx = tree.query(np.column_stack(to_xy(d.lat, d.lon, lat0, lon0)))
road = dist * config.ROAD_DETOUR_FACTOR
rng_km = d.battery_pct.to_numpy() * config.KM_PER_BATTERY_PCT
slots = np.floor(m.spots * config.RUSH_WINDOW_MIN / config.SESSION_MIN).astype(int).to_numpy()
load = np.bincount(idx, minlength=len(m))
print(f"median km to nearest: {np.median(road):.2f}, 95th pct: {np.percentile(road,95):.2f}, min range km: {rng_km.min():.1f}")
print(f"drivers out of range of nearest: {(road > rng_km).sum()}")
print(f"total slots {slots.sum()} vs drivers {len(d)}")
print(f"stations with more arrivals than slots: {(load > slots).sum()}, drivers over capacity: {np.clip(load-slots,0,None).sum()}")
