"""SIMULATED EV disaster and charging demand simulator.

All driver arrivals, battery levels, travel distances, failure events, and
wait times are SIMULATED from assumptions in config.py (not live measurements).
"""

from functools import lru_cache
import numpy as np
import pandas as pd

import config
from src.geo import haversine_matrix_km, road_distance_km, shift_coordinates_km


VALID_SCENARIOS = ("normal", "blackout", "random_failure", "evacuation", "combined")
VALID_POLICIES = ("nearest", "bedrock")


@lru_cache(maxsize=4)
def _load_all_city_stations() -> pd.DataFrame:
    """Load the cleaned 4,500-row real-city dataset (cached)."""
    if config.CITY_STATIONS_CSV_PATH.exists():
        return pd.read_csv(config.CITY_STATIONS_CSV_PATH)
    from src.data.eda import run_eda
    run_eda()
    return pd.read_csv(config.CITY_STATIONS_CSV_PATH)


def get_city_stations(city: str) -> pd.DataFrame:
    """Return stations for a given city (case-insensitive match)."""
    df = _load_all_city_stations()
    mask = df["city"].str.lower() == str(city).strip().lower()
    sub = df[mask].copy().reset_index(drop=True)
    if sub.empty:
        available = sorted(df["city"].unique().tolist())
        raise ValueError(f"Unknown city '{city}'. Available cities: {available}")
    return sub


def is_open_at_hour(availability: pd.Series, hour: int = config.RUSH_START_HOUR) -> np.ndarray:
    """Check whether stations are open at the given start hour (0-23)."""
    avail = availability.astype(str).str.strip()
    open_24_7 = avail == "24/7"
    open_6_22 = (avail == "6:00-22:00") & (6 <= hour < 22)
    open_9_18 = (avail == "9:00-18:00") & (9 <= hour < 18)
    return (open_24_7 | open_6_22 | open_9_18).to_numpy()


def compute_station_slots(spots: np.ndarray, window_min: float, session_min: float) -> np.ndarray:
    """Slots per station = floor(spots * window_min / session_min)."""
    return np.floor(spots * (window_min / session_min)).astype(int)


def compute_wait_min(k_zero_based: int, spots: int, session_min: float) -> float:
    """Wait (SIMULATED) for the k-th arrival (from 0) = max(0, k - spots + 1) * session_min / spots."""
    return max(0.0, (k_zero_based - spots + 1) * session_min / max(1, spots))


def _generate_initial_failures(
    stations_df: pd.DataFrame,
    scenario: str,
    rng: np.random.Generator,
    blackout_radius_km: float,
    forced_failed_ids: set[str] | None = None,
) -> np.ndarray:
    """Generate seed-deterministic station failures independent of policy."""
    n = len(stations_df)
    failed = np.zeros(n, dtype=bool)
    lats = stations_df["Latitude"].to_numpy()
    lons = stations_df["Longitude"].to_numpy()

    if scenario in ("blackout", "combined"):
        epi_idx = int(rng.integers(0, n))
        dist_from_epi = haversine_matrix_km(
            np.array([lats[epi_idx]]), np.array([lons[epi_idx]]), lats, lons
        )[0]
        failed |= dist_from_epi <= blackout_radius_km

    if scenario in ("random_failure", "combined"):
        age = np.maximum(0.0, config.CURRENT_YEAR - stations_df["Installation Year"].to_numpy())
        base_prob = (
            stations_df["Maintenance Frequency"]
            .map(config.FAIL_PROB_BY_MAINTENANCE)
            .fillna(0.12)
            .to_numpy()
        )
        p_fail = np.clip(base_prob * (1.0 + config.FAIL_PROB_PER_YEAR_AGE * age), 0.0, 1.0)
        failed |= rng.random(n) < p_fail

    if forced_failed_ids:
        failed |= stations_df["Station ID"].isin(forced_failed_ids).to_numpy()

    return failed


def _generate_drivers(
    stations_df: pd.DataFrame,
    scenario: str,
    rng: np.random.Generator,
    arrival_share: float,
    evac_surge: float,
    evac_shift_km: float,
) -> pd.DataFrame:
    """Generate SIMULATED drivers around the city's mean station lat/lon."""
    base_drivers = float(stations_df["Usage Stats (avg users/day)"].sum()) * arrival_share
    if scenario in ("evacuation", "combined"):
        base_drivers *= evac_surge
    n_drivers = max(1, int(round(base_drivers)))

    mean_lat = float(stations_df["Latitude"].mean())
    mean_lon = float(stations_df["Longitude"].mean())
    std_lat = max(1e-4, float(stations_df["Latitude"].std(ddof=0)) * config.DRIVER_SPREAD_FACTOR)
    std_lon = max(1e-4, float(stations_df["Longitude"].std(ddof=0)) * config.DRIVER_SPREAD_FACTOR)

    d_lats = rng.normal(mean_lat, std_lat, size=n_drivers)
    d_lons = rng.normal(mean_lon, std_lon, size=n_drivers)

    if scenario in ("evacuation", "combined"):
        bearing = float(rng.uniform(0.0, 2.0 * np.pi))
        d_lats, d_lons = shift_coordinates_km(d_lats, d_lons, evac_shift_km, bearing)

    b_min, b_max = config.BATTERY_PCT_RANGE
    battery_pct = rng.uniform(b_min, b_max, size=n_drivers)

    return pd.DataFrame(
        {
            "driver_id": np.arange(n_drivers, dtype=int),
            "lat": d_lats,
            "lon": d_lons,
            "battery_pct": battery_pct,
        }
    )


def _simulate_nearest(
    drivers_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    road_km_mat: np.ndarray,
    initial_failed: np.ndarray,
    open_mask: np.ndarray,
    spots: np.ndarray,
    slots: np.ndarray,
    session_min: float,
    max_wait_min: float,
    cascade_threshold: float,
    cascade_max_rounds: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Run baseline nearest-station routing with overload cascades (SIMULATED)."""
    n_drivers = len(drivers_df)
    n_stations = len(stations_df)
    ranges_km = drivers_df["battery_pct"].to_numpy() * config.KM_PER_BATTERY_PCT

    failed = initial_failed.copy()
    cascade_rounds = 0

    assigned_station = np.full(n_drivers, -1, dtype=int)
    status = np.full(n_drivers, "stranded", dtype=object)
    wait_min = np.full(n_drivers, max_wait_min, dtype=float)
    station_load = np.zeros(n_stations, dtype=int)

    for rnd in range(cascade_max_rounds + 1):
        working = (~failed) & open_mask
        assigned_station.fill(-1)
        status.fill("stranded")
        wait_min.fill(max_wait_min)
        station_load.fill(0)

        if not np.any(working):
            break

        # Mask unavailable or out-of-range stations with +inf
        eligible_mat = np.where(
            working[None, :] & (road_km_mat <= ranges_km[:, None]),
            road_km_mat,
            np.inf,
        )
        nearest_idx = np.argmin(eligible_mat, axis=1)
        nearest_dist = eligible_mat[np.arange(n_drivers), nearest_idx]
        reachable = np.isfinite(nearest_dist)

        # Group reachable drivers by nearest station, ordered by arrival distance
        tripped_any = False
        for s_idx in range(n_stations):
            if not working[s_idx]:
                continue
            d_indices = np.where(reachable & (nearest_idx == s_idx))[0]
            if len(d_indices) == 0:
                continue
            # Sort arrivals by road distance (closer drivers arrive earlier)
            d_indices = d_indices[np.argsort(nearest_dist[d_indices], kind="mergesort")]
            arrivals = len(d_indices)
            if rnd < cascade_max_rounds and arrivals > cascade_threshold * slots[s_idx]:
                failed[s_idx] = True
                tripped_any = True
                continue

            s_spots = int(spots[s_idx])
            served_count = 0
            for k, d_idx in enumerate(d_indices):
                w = compute_wait_min(k, s_spots, session_min)
                if w <= max_wait_min:
                    assigned_station[d_idx] = s_idx
                    status[d_idx] = "served"
                    wait_min[d_idx] = w
                    served_count += 1
                else:
                    assigned_station[d_idx] = s_idx
                    status[d_idx] = "stranded"
                    wait_min[d_idx] = max_wait_min
            station_load[s_idx] = served_count

        if tripped_any:
            cascade_rounds += 1
        else:
            break

    return assigned_station, status, wait_min, failed, station_load, cascade_rounds


def run_scenario(
    city: str,
    scenario: str,
    policy: str,
    seed: int = 0,
    params: dict | None = None,
    return_details: bool = False,
) -> dict:
    """Run one SIMULATED disaster/demand scenario for a city and policy.

    Exact interface preserved:
    run_scenario(city, scenario, policy, seed=0, params=None, return_details=False)
    returns stranded_pct, avg_wait_min, p95_wait_min, n_drivers, n_failed, cascade_rounds
    (and drivers_df, stations_df when return_details=True).
    """
    if scenario not in VALID_SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Valid: {VALID_SCENARIOS}")
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unknown policy '{policy}'. Valid: {VALID_POLICIES}")

    p = params or {}
    arrival_share = float(p.get("arrival_share", config.ARRIVAL_SHARE))
    blackout_radius_km = float(p.get("blackout_radius_km", config.BLACKOUT_RADIUS_KM))
    evac_surge = float(p.get("evac_surge", config.EVAC_SURGE))
    evac_shift_km = float(p.get("evac_shift_km", config.EVAC_SHIFT_KM))
    window_min = float(p.get("rush_window_min", config.RUSH_WINDOW_MIN))
    session_min = float(p.get("session_min", config.SESSION_MIN))
    max_wait_min = float(p.get("max_wait_min", config.MAX_WAIT_MIN))
    start_hour = int(p.get("rush_start_hour", config.RUSH_START_HOUR))
    enable_cascade = bool(p.get("enable_cascade", config.ENABLE_OVERLOAD_CASCADE))
    cascade_threshold = float(p.get("cascade_threshold", config.CASCADE_THRESHOLD))
    cascade_max_rounds = int(p.get("cascade_max_rounds", config.CASCADE_MAX_ROUNDS)) if enable_cascade else 0
    forced_failed_ids = set(p.get("forced_failed_ids", []))
    extra_stations_df = p.get("extra_stations_df")

    base_stations_df = get_city_stations(city)

    # Seed-deterministic disaster + driver generation on base city (never shifted by extra_stations_df)
    rng = np.random.default_rng(seed)
    base_failed = _generate_initial_failures(
        base_stations_df, scenario, rng, blackout_radius_km, forced_failed_ids
    )
    drivers_df = _generate_drivers(
        base_stations_df, scenario, rng, arrival_share, evac_surge, evac_shift_km
    )

    if extra_stations_df is not None and len(extra_stations_df) > 0:
        stations_df = pd.concat([base_stations_df, extra_stations_df], ignore_index=True)
        extra_failed = extra_stations_df["Station ID"].isin(forced_failed_ids).to_numpy(dtype=bool)
        initial_failed = np.concatenate([base_failed, extra_failed])
    else:
        stations_df = base_stations_df
        initial_failed = base_failed

    open_mask = is_open_at_hour(stations_df["Availability"], start_hour)
    spots = stations_df["Parking Spots"].to_numpy(dtype=int)
    slots = compute_station_slots(spots, window_min, session_min)

    straight_km_mat = haversine_matrix_km(
        drivers_df["lat"].to_numpy(),
        drivers_df["lon"].to_numpy(),
        stations_df["Latitude"].to_numpy(),
        stations_df["Longitude"].to_numpy(),
    )
    road_km_mat = road_distance_km(straight_km_mat)

    if policy == "nearest":
        assigned_idx, status, wait_min, final_failed, station_load, cascade_rounds = _simulate_nearest(
            drivers_df=drivers_df,
            stations_df=stations_df,
            road_km_mat=road_km_mat,
            initial_failed=initial_failed,
            open_mask=open_mask,
            spots=spots,
            slots=slots,
            session_min=session_min,
            max_wait_min=max_wait_min,
            cascade_threshold=cascade_threshold,
            cascade_max_rounds=cascade_max_rounds,
        )
    else:
        from src.agents.bedrock import assign_bedrock
        assigned_idx, status, wait_min, final_failed, station_load, cascade_rounds = assign_bedrock(
            drivers_df=drivers_df,
            stations_df=stations_df,
            road_km_mat=road_km_mat,
            initial_failed=initial_failed,
            open_mask=open_mask,
            spots=spots,
            slots=slots,
            session_min=session_min,
            max_wait_min=max_wait_min,
        )

    n_drivers = len(drivers_df)
    stranded_mask = status != "served"
    stranded_pct = round(100.0 * float(np.mean(stranded_mask)), 2)

    served_waits = wait_min[~stranded_mask]
    if len(served_waits) > 0:
        avg_wait_min = round(float(np.mean(served_waits)), 2)
        p95_wait_min = round(float(np.percentile(served_waits, 95)), 2)
    else:
        avg_wait_min = float(max_wait_min)
        p95_wait_min = float(max_wait_min)

    result = {
        "stranded_pct": stranded_pct,
        "avg_wait_min": avg_wait_min,
        "p95_wait_min": p95_wait_min,
        "n_drivers": int(n_drivers),
        "n_failed": int(np.sum(final_failed)),
        "cascade_rounds": int(cascade_rounds),
    }

    if return_details:
        station_ids = stations_df["Station ID"].to_numpy()
        assigned_station_id = np.where(assigned_idx >= 0, station_ids[assigned_idx], None)
        out_drivers = pd.DataFrame(
            {
                "driver_id": drivers_df["driver_id"],
                "lat": drivers_df["lat"],
                "lon": drivers_df["lon"],
                "battery_pct": np.round(drivers_df["battery_pct"], 2),
                "assigned_station_id": assigned_station_id,
                "status": status,
                "wait_min": np.round(wait_min, 2),
            }
        )
        out_stations = pd.DataFrame(
            {
                "station_id": stations_df["Station ID"],
                "failed": final_failed,
                "load": station_load,
                "lat": stations_df["Latitude"],
                "lon": stations_df["Longitude"],
                "spots": spots,
                "slots": slots,
                "open_at_start": open_mask,
            }
        )
        result["drivers_df"] = out_drivers
        result["stations_df"] = out_stations

    return result


if __name__ == "__main__":
    print("=== PHASE 2 SIMULATOR: MUMBAI NEAREST BASELINE (20 SEEDS, SIMULATED) ===")
    for sc in VALID_SCENARIOS:
        runs = [run_scenario("Mumbai", sc, "nearest", seed=s) for s in range(20)]
        print(
            f"{sc:15s} | stranded={np.mean([r['stranded_pct'] for r in runs]):5.1f}% "
            f"| avg_wait={np.mean([r['avg_wait_min'] for r in runs]):5.1f} min "
            f"| p95_wait={np.mean([r['p95_wait_min'] for r in runs]):5.1f} min "
            f"| failed={np.mean([r['n_failed'] for r in runs]):4.1f} "
            f"| cascades={np.mean([r['cascade_rounds'] for r in runs]):4.2f}"
        )
    print("\n--- Sensitivity to ARRIVAL_SHARE (Mumbai, normal, 20 seeds, SIMULATED) ---")
    for share in (0.05, 0.10, 0.15):
        runs = [
            run_scenario("Mumbai", "normal", "nearest", seed=s, params={"arrival_share": share})
            for s in range(20)
        ]
        print(f"ARRIVAL_SHARE={share:.2f} -> stranded={np.mean([r['stranded_pct'] for r in runs]):5.1f}%")
