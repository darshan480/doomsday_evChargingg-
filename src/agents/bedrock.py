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


UNREACHABLE_PENALTY = 1e6
PRIORITY_WAVE_SIZE = 700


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
    """Solve capacity-aware assignment via SciPy linear_sum_assignment in low-battery waves.

    Sorting candidates by battery_pct ascending gives low-battery drivers priority
    for scarce reachable slots while keeping each linear_sum_assignment subproblem
    well-conditioned and fast even when total demand exceeds city slot capacity.
    """
    if len(obs.candidate_drivers) == 0 or len(obs.slot_station_idx) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    order = np.argsort(obs.battery_pct[obs.candidate_drivers], kind="mergesort")
    d_sorted = obs.candidate_drivers[order]
    avail_slots = np.ones(len(obs.slot_station_idx), dtype=bool)

    assigned_drivers: list[int] = []
    assigned_stations: list[int] = []

    for start in range(0, len(d_sorted), PRIORITY_WAVE_SIZE):
        slot_ids = np.where(avail_slots)[0]
        if len(slot_ids) == 0:
            break

        batch = d_sorted[start : start + PRIORITY_WAVE_SIZE]
        s_per_slot = obs.slot_station_idx[slot_ids]
        reach = obs.reachable_mat[np.ix_(batch, s_per_slot)]

        has_reach = np.any(reach, axis=1)
        batch = batch[has_reach]
        if len(batch) == 0:
            continue
        reach = reach[has_reach]

        trav = obs.travel_min_mat[np.ix_(batch, s_per_slot)]
        cost_matrix = np.where(
            reach,
            trav + obs.slot_wait_min[slot_ids][None, :],
            UNREACHABLE_PENALTY + trav,
        )

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        valid = reach[row_ind, col_ind]

        assigned_drivers.extend(batch[row_ind[valid]].tolist())
        assigned_stations.extend(s_per_slot[col_ind[valid]].tolist())
        avail_slots[slot_ids[col_ind[valid]]] = False

    return np.array(assigned_drivers, dtype=int), np.array(assigned_stations, dtype=int)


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


def _eval_pair(args: tuple[str, str, int]):
    from src.sim.simulator import run_scenario
    city, sc, seed = args
    return sc, run_scenario(city, sc, "nearest", seed=seed), run_scenario(city, sc, "bedrock", seed=seed)


if __name__ == "__main__":
    import time
    from concurrent.futures import ProcessPoolExecutor
    from src.sim.simulator import VALID_SCENARIOS

    t0 = time.time()
    tasks = [("Mumbai", sc, s) for sc in VALID_SCENARIOS for s in range(20)]
    by_sc = {sc: {"n": [], "b": []} for sc in VALID_SCENARIOS}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for sc, nr, br in ex.map(_eval_pair, tasks):
            by_sc[sc]["n"].append(nr)
            by_sc[sc]["b"].append(br)

    print("=== PHASE 3: MUMBAI NEAREST vs BEDROCK (20 SEEDS, SIMULATED) ===")
    for sc in VALID_SCENARIOS:
        nr = by_sc[sc]["n"]
        br = by_sc[sc]["b"]
        ns = np.mean([r["stranded_pct"] for r in nr])
        bs = np.mean([r["stranded_pct"] for r in br])
        nw = np.mean([r["avg_wait_min"] for r in nr])
        bw = np.mean([r["avg_wait_min"] for r in br])
        np95 = np.mean([r["p95_wait_min"] for r in nr])
        bp95 = np.mean([r["p95_wait_min"] for r in br])
        print(
            f"{sc:15s} | nearest: {ns:5.1f}% str, {nw:4.1f}m avg ({np95:4.1f}m p95) "
            f"| bedrock: {bs:5.1f}% str, {bw:4.1f}m avg ({bp95:4.1f}m p95) "
            f"| delta={bs - ns:+5.1f}%"
        )
    print(f"Completed 200 simulation runs in {time.time() - t0:.1f}s")
