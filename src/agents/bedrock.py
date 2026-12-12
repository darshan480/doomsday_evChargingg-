"""BEDROCK capacity-aware EV routing policy (observe -> decide -> act).

Uses SciPy linear_sum_assignment with one column per valid station slot
(wait <= MAX_WAIT_MIN), prioritizing low-battery drivers while minimizing
total travel time + simulated wait time.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import config
from src.sim.simulator import compute_wait_min


UNREACHABLE_COST = 1e6
BATTERY_PRIORITY_WEIGHT = 3.0  # bonus minutes per % below BATTERY_MAX_PCT


@dataclass
class BedrockObservation:
    """Observed system state for capacity-aware matching."""

    n_drivers: int
    n_stations: int
    working_stations: np.ndarray
    candidate_drivers: np.ndarray
    slot_station_idx: np.ndarray
    slot_wait_min: np.ndarray
    travel_min_mat: np.ndarray
    reachable_mat: np.ndarray
    battery_pct: np.ndarray


def observe(
    drivers_df: pd.DataFrame,
    road_km_mat: np.ndarray,
    initial_failed: np.ndarray,
    open_mask: np.ndarray,
    spots: np.ndarray,
    slots: np.ndarray,
    session_min: float,
    max_wait_min: float,
) -> BedrockObservation:
    """Observe working open stations, valid wait<=60 slots, and reachable drivers."""
    n_drivers = len(drivers_df)
    n_stations = len(spots)
    working = (~initial_failed) & open_mask & (slots > 0)

    slot_station_list = []
    slot_wait_list = []
    for s_idx in np.where(working)[0]:
        s_spots = int(spots[s_idx])
        s_slots = int(slots[s_idx])
        for k in range(s_slots):
            w = compute_wait_min(k, s_spots, session_min)
            if w <= max_wait_min:
                slot_station_list.append(s_idx)
                slot_wait_list.append(w)
            else:
                break

    slot_station_idx = np.array(slot_station_list, dtype=int)
    slot_wait_min = np.array(slot_wait_list, dtype=float)

    battery_pct = drivers_df["battery_pct"].to_numpy(dtype=float)
    ranges_km = battery_pct * config.KM_PER_BATTERY_PCT
    reachable_mat = working[None, :] & (road_km_mat <= ranges_km[:, None])
    travel_min_mat = (road_km_mat / config.AVG_CITY_SPEED_KMH) * 60.0

    has_any_reachable = np.any(reachable_mat, axis=1)
    candidate_drivers = np.where(has_any_reachable)[0]

    return BedrockObservation(
        n_drivers=n_drivers,
        n_stations=n_stations,
        working_stations=working,
        candidate_drivers=candidate_drivers,
        slot_station_idx=slot_station_idx,
        slot_wait_min=slot_wait_min,
        travel_min_mat=travel_min_mat,
        reachable_mat=reachable_mat,
        battery_pct=battery_pct,
    )


def decide(obs: BedrockObservation) -> tuple[np.ndarray, np.ndarray]:
    """Solve optimal bipartite assignment via SciPy linear_sum_assignment."""
    if len(obs.candidate_drivers) == 0 or len(obs.slot_station_idx) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    d_idx = obs.candidate_drivers
    s_per_slot = obs.slot_station_idx

    # Build (n_candidates x n_slots) cost matrix vectorized
    slot_travel = obs.travel_min_mat[np.ix_(d_idx, s_per_slot)]
    slot_reachable = obs.reachable_mat[np.ix_(d_idx, s_per_slot)]
    battery_bonus = (config.BATTERY_PCT_RANGE[1] - obs.battery_pct[d_idx]) * BATTERY_PRIORITY_WEIGHT

    raw_cost = slot_travel + obs.slot_wait_min[None, :] - battery_bonus[:, None]
    cost_matrix = np.where(slot_reachable, raw_cost, UNREACHABLE_COST)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    valid = cost_matrix[row_ind, col_ind] < (UNREACHABLE_COST * 0.5)
    return d_idx[row_ind[valid]], s_per_slot[col_ind[valid]]


def act(
    obs: BedrockObservation,
    assigned_drivers: np.ndarray,
    assigned_stations: np.ndarray,
    initial_failed: np.ndarray,
    spots: np.ndarray,
    session_min: float,
    max_wait_min: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Commit assignments and compute exact station-level waits and loads."""
    assigned_station = np.full(obs.n_drivers, -1, dtype=int)
    status = np.full(obs.n_drivers, "stranded", dtype=object)
    wait_min = np.full(obs.n_drivers, max_wait_min, dtype=float)
    station_load = np.zeros(obs.n_stations, dtype=int)

    # Group assigned drivers by station and order by travel time
    station_to_drivers: dict[int, list[int]] = {}
    for d_i, s_i in zip(assigned_drivers, assigned_stations):
        station_to_drivers.setdefault(int(s_i), []).append(int(d_i))

    for s_i, d_list in station_to_drivers.items():
        d_arr = np.array(d_list, dtype=int)
        d_arr = d_arr[np.argsort(obs.travel_min_mat[d_arr, s_i], kind="mergesort")]
        s_spots = int(spots[s_i])
        served = 0
        for k, d_i in enumerate(d_arr):
            w = compute_wait_min(k, s_spots, session_min)
            assigned_station[d_i] = s_i
            if w <= max_wait_min:
                status[d_i] = "served"
                wait_min[d_i] = w
                served += 1
            else:
                status[d_i] = "stranded"
                wait_min[d_i] = max_wait_min
        station_load[s_i] = served

    # Capacity-aware assignment prevents overload cascades (cascade_rounds = 0)
    return assigned_station, status, wait_min, initial_failed.copy(), station_load, 0


def assign_bedrock(
    drivers_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    road_km_mat: np.ndarray,
    initial_failed: np.ndarray,
    open_mask: np.ndarray,
    spots: np.ndarray,
    slots: np.ndarray,
    session_min: float,
    max_wait_min: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Execute observe -> decide -> act for BEDROCK capacity-aware routing."""
    obs = observe(
        drivers_df=drivers_df,
        road_km_mat=road_km_mat,
        initial_failed=initial_failed,
        open_mask=open_mask,
        spots=spots,
        slots=slots,
        session_min=session_min,
        max_wait_min=max_wait_min,
    )
    assigned_drivers, assigned_stations = decide(obs)
    return act(
        obs=obs,
        assigned_drivers=assigned_drivers,
        assigned_stations=assigned_stations,
        initial_failed=initial_failed,
        spots=spots,
        session_min=session_min,
        max_wait_min=max_wait_min,
    )
