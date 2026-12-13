"""Phase 8: Infrastructure Planner Agent (Doom Score + KMeans Siting + Re-simulation).

All stranded counts, doom scores, and before/after improvements are SIMULATED.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

import config
from src.agents.risk_agent import assess_stations_risk
from src.sim.simulator import VALID_SCENARIOS, get_city_stations, run_scenario


def compute_doom_scores(
    city: str,
    scenario: str = "blackout",
    seed: int = 0,
    top_candidates: int = 25,
    top_n: int = 10,
) -> list[dict]:
    """Identify which working station failures hurt most (extra stranded drivers if removed)."""
    base = run_scenario(city, scenario, policy="nearest", seed=seed, return_details=True)
    base_stranded = int(round(base["stranded_pct"] / 100.0 * base["n_drivers"]))
    st_out = base["stations_df"]
    city_df = assess_stations_risk(get_city_stations(city))

    working = st_out[(~st_out["failed"]) & st_out["open_at_start"]].copy()
    if working.empty:
        return []

    # Screen stations with highest current load or highest parking spots
    top_by_load = working.sort_values("load", ascending=False).head(top_candidates)["station_id"].tolist()
    top_by_spots = working.sort_values("spots", ascending=False).head(10)["station_id"].tolist()
    candidate_ids = list(dict.fromkeys(top_by_load + top_by_spots))

    meta = city_df.set_index("Station ID")
    records = []
    for sid in candidate_ids:
        res_without = run_scenario(
            city,
            scenario,
            policy="nearest",
            seed=seed,
            params={"forced_failed_ids": [sid]},
            return_details=False,
        )
        new_stranded = int(round(res_without["stranded_pct"] / 100.0 * res_without["n_drivers"]))
        extra_stranded = max(0, new_stranded - base_stranded)
        row_meta = meta.loc[sid]
        st_row = working[working["station_id"] == sid].iloc[0]
        records.append(
            {
                "station_id": sid,
                "address": str(row_meta["Address"]),
                "lat": float(row_meta["Latitude"]),
                "lon": float(row_meta["Longitude"]),
                "spots": int(st_row["spots"]),
                "current_load": int(st_row["load"]),
                "extra_stranded_drivers": int(extra_stranded),
                "stranded_pct_without": float(res_without["stranded_pct"]),
                "risk_badge": str(row_meta["risk_badge"]),
                "reliability_score": float(row_meta["reliability_score"]),
            }
        )

    records.sort(key=lambda r: (r["extra_stranded_drivers"], r["current_load"]), reverse=True)
    return records[:top_n]


def _build_new_stations_df(
    city: str,
    centers: np.ndarray,
    new_spots: int = 8,
    new_kw: int = 150,
) -> pd.DataFrame:
    """Create synthetic station rows for proposed KMeans sites so the simulator can evaluate them."""
    rows = []
    for i, (lat, lon) in enumerate(centers, 1):
        rows.append(
            {
                "Station ID": f"NEW-{city[:3].upper()}-{i:02d}",
                "Latitude": float(lat),
                "Longitude": float(lon),
                "Address": f"Proposed Site #{i}, {city}",
                "Charger Type": "DC Fast Charger",
                "Cost (USD/kWh)": 0.25,
                "Availability": "24/7",
                "Distance to City (km)": 0.0,
                "Usage Stats (avg users/day)": 0,  # adding capacity only; do not inflate city demand
                "Station Operator": "BEDROCK Planned",
                "Charging Capacity (kW)": int(new_kw),
                "Connector Types": "CCS, Type 2, CHAdeMO",
                "Installation Year": config.CURRENT_YEAR,
                "Renewable Energy Source": "Yes",
                "Reviews (Rating)": 4.5,
                "Parking Spots": int(new_spots),
                "Maintenance Frequency": "Monthly",
                "is_fake_city": False,
                "city": city,
                "is_ac_charger": False,
                "ac_high_kw_flag": False,
                "age_years": 0,
                "reliability_score": 95.0,
                "risk_badge": "Low",
            }
        )
    return pd.DataFrame(rows)


def run_planner_analysis(
    city: str,
    k_new: int = 3,
    scenario: str = "blackout",
    seed: int = 0,
    new_spots: int = 8,
    new_kw: int = 150,
) -> dict:
    """Compute doom scores, cluster unserved drivers via KMeans, and measure before/after impact."""
    if scenario not in VALID_SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Valid: {VALID_SCENARIOS}")

    k_new = max(1, min(15, int(k_new)))
    before_nearest = run_scenario(city, scenario, "nearest", seed=seed, return_details=True)
    before_bedrock = run_scenario(city, scenario, "bedrock", seed=seed, return_details=True)

    doom_top = compute_doom_scores(city=city, scenario=scenario, seed=seed, top_candidates=25, top_n=10)

    # Cluster unserved drivers (prefer bedrock unserved if enough clusters exist, else nearest unserved)
    bed_unserved = before_bedrock["drivers_df"][before_bedrock["drivers_df"]["status"] != "served"]
    near_unserved = before_nearest["drivers_df"][before_nearest["drivers_df"]["status"] != "served"]

    if len(bed_unserved) >= k_new:
        cluster_source = bed_unserved
        cluster_source_label = "BEDROCK unserved drivers"
    elif len(near_unserved) >= k_new:
        cluster_source = near_unserved
        cluster_source_label = "Nearest-policy unserved drivers"
    else:
        cluster_source = before_nearest["drivers_df"]
        cluster_source_label = "All simulated drivers (few unserved)"

    coords = cluster_source[["lat", "lon"]].to_numpy(dtype=float)
    n_clusters = min(k_new, len(coords))
    km = KMeans(n_clusters=n_clusters, random_state=config.ML_RANDOM_STATE, n_init=10)
    labels = km.fit_predict(coords)
    centers = km.cluster_centers_

    new_stations_df = _build_new_stations_df(city, centers, new_spots=new_spots, new_kw=new_kw)

    after_nearest = run_scenario(
        city,
        scenario,
        "nearest",
        seed=seed,
        params={"extra_stations_df": new_stations_df},
        return_details=False,
    )
    after_bedrock = run_scenario(
        city,
        scenario,
        "bedrock",
        seed=seed,
        params={"extra_stations_df": new_stations_df},
        return_details=False,
    )

    suggested_sites = []
    for i, row in new_stations_df.iterrows():
        cluster_sz = int(np.sum(labels == i))
        suggested_sites.append(
            {
                "site_id": row["Station ID"],
                "lat": round(float(row["Latitude"]), 5),
                "lon": round(float(row["Longitude"]), 5),
                "spots": int(row["Parking Spots"]),
                "kw": int(row["Charging Capacity (kW)"]),
                "unserved_cluster_drivers": cluster_sz,
            }
        )

    n_drv = before_nearest["n_drivers"]
    near_before_cnt = round(before_nearest["stranded_pct"] / 100.0 * n_drv)
    near_after_cnt = round(after_nearest["stranded_pct"] / 100.0 * n_drv)
    bed_before_cnt = round(before_bedrock["stranded_pct"] / 100.0 * n_drv)
    bed_after_cnt = round(after_bedrock["stranded_pct"] / 100.0 * n_drv)

    return {
        "city": city,
        "scenario": scenario,
        "seed": int(seed),
        "k_new": int(n_clusters),
        "cluster_source": cluster_source_label,
        "top_critical_stations": doom_top,
        "suggested_sites": suggested_sites,
        "improvement": {
            "before_stranded_pct": before_nearest["stranded_pct"],
            "after_stranded_pct": after_nearest["stranded_pct"],
            "stranded_delta_pp": round(after_nearest["stranded_pct"] - before_nearest["stranded_pct"], 2),
            "drivers_rescued_nearest": max(0, near_before_cnt - near_after_cnt),
            "before_avg_wait_nearest": before_nearest["avg_wait_min"],
            "after_avg_wait_nearest": after_nearest["avg_wait_min"],
            "bedrock_before_stranded_pct": before_bedrock["stranded_pct"],
            "bedrock_after_stranded_pct": after_bedrock["stranded_pct"],
            "bedrock_delta_pp": round(after_bedrock["stranded_pct"] - before_bedrock["stranded_pct"], 2),
            "drivers_rescued_bedrock": max(0, bed_before_cnt - bed_after_cnt),
        },
        "unserved_points_sample": cluster_source[["lat", "lon", "battery_pct"]].head(200).to_dict(orient="records"),
        "is_simulated": True,
    }


if __name__ == "__main__":
    print("=== PHASE 8 PLANNER AGENT TEST (MUMBAI, COMBINED, K=5, SEED=0, SIMULATED) ===")
    res = run_planner_analysis(city="Mumbai", k_new=5, scenario="combined", seed=0)
    print("Top 5 Critical Stations (Doom Score = extra stranded drivers if removed):")
    for d in res["top_critical_stations"][:5]:
        print(
            f"  {d['station_id']} | +{d['extra_stranded_drivers']} extra stranded | "
            f"spots={d['spots']} load={d['current_load']} | risk={d['risk_badge']}"
        )
    print(f"\nCluster source: {res['cluster_source']}")
    for s in res["suggested_sites"]:
        print(f"  {s['site_id']} @ ({s['lat']}, {s['lon']}) | cluster={s['unserved_cluster_drivers']} drivers | {s['spots']} spots, {s['kw']} kW")
    imp = res["improvement"]
    print(
        f"\nMeasured Re-Simulation Improvement:\n"
        f"  Nearest stranded: {imp['before_stranded_pct']:.2f}% -> {imp['after_stranded_pct']:.2f}% "
        f"({imp['stranded_delta_pp']:+.2f} pp, {imp['drivers_rescued_nearest']} drivers helped)\n"
        f"  BEDROCK stranded: {imp['bedrock_before_stranded_pct']:.2f}% -> {imp['bedrock_after_stranded_pct']:.2f}% "
        f"({imp['bedrock_delta_pp']:+.2f} pp, {imp['drivers_rescued_bedrock']} drivers helped)"
    )
