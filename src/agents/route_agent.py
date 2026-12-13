"""Route agent: recommends top 3 reachable EV charging stations with plain-English reasons."""

import numpy as np
import pandas as pd

import config
from src.agents.risk_agent import assess_stations_risk
from src.agents.wait_predictor import predict_station_waits
from src.geo import haversine_matrix_km, road_distance_km
from src.sim.simulator import get_city_stations, is_open_at_hour


VALID_MODES = ("Fastest", "Cheapest", "Greenest", "Most Reliable")


def _build_reason(row: pd.Series, mode: str) -> str:
    """Generate a concise human-readable reason explaining why this station ranked high."""
    parts = []
    if mode == "Fastest":
        parts.append(
            f"Lowest total time ({row['total_min']:.1f} min = "
            f"{row['drive_min']:.1f}m drive + {row['predicted_wait_min']:.1f}m SIMULATED wait + {row['charge_min']:.1f}m charge)"
        )
    elif mode == "Cheapest":
        parts.append(
            f"Lowest estimated cost (${row['estimated_cost_usd']:.2f} at ${row['Cost (USD/kWh)']:.2f}/kWh)"
        )
    elif mode == "Greenest":
        green_label = "Renewable energy" if row["Renewable Energy Source"] == "Yes" else "Non-renewable grid"
        parts.append(f"{green_label}; total time {row['total_min']:.1f} min")
    elif mode == "Most Reliable":
        parts.append(
            f"Reliability {row['reliability_score']:.0f}/100 ({row['risk_badge']} risk, "
            f"{row['Maintenance Frequency']} maint., built {int(row['Installation Year'])})"
        )

    parts.append(f"{row['road_km']:.1f} km road ({row['Charging Capacity (kW)']} kW)")
    if row.get("ac_high_kw_flag", False):
        parts.append("Note: dataset flags AC >22 kW")
    return " | ".join(parts)


def recommend_top_stations(
    city: str,
    user_lat: float | None = None,
    user_lon: float | None = None,
    battery_pct: float = 20.0,
    connector: str = "Any",
    mode: str = "Fastest",
    hour: int = config.RUSH_START_HOUR,
    failed_ids: set[str] | None = None,
    scenario: str = "normal",
    top_k: int = 3,
) -> dict:
    """Return top_k reachable, open, working stations with time, cost, wait, and reasons."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode '{mode}'. Valid modes: {VALID_MODES}")

    stations_df = assess_stations_risk(get_city_stations(city))
    if user_lat is None or user_lon is None:
        user_lat = float(stations_df["Latitude"].mean())
        user_lon = float(stations_df["Longitude"].mean())

    failed_set = set(failed_ids or [])
    is_working = ~stations_df["Station ID"].isin(failed_set).to_numpy(dtype=bool)
    is_open = is_open_at_hour(stations_df["Availability"], hour)

    conn_clean = str(connector or "Any").strip().lower()
    if conn_clean in ("", "any", "all"):
        conn_ok = np.ones(len(stations_df), dtype=bool)
    else:
        conn_ok = (
            stations_df["Connector Types"]
            .astype(str)
            .str.lower()
            .str.contains(conn_clean, regex=False, na=False)
            .to_numpy()
        )

    straight_km = haversine_matrix_km(
        np.array([float(user_lat)]),
        np.array([float(user_lon)]),
        stations_df["Latitude"].to_numpy(dtype=float),
        stations_df["Longitude"].to_numpy(dtype=float),
    )[0]
    road_km = road_distance_km(straight_km)
    max_range_km = float(battery_pct) * config.KM_PER_BATTERY_PCT
    in_range = road_km <= max_range_km

    stations_df["straight_km"] = np.round(straight_km, 2)
    stations_df["road_km"] = np.round(road_km, 2)
    stations_df["is_working"] = is_working
    stations_df["is_open"] = is_open
    stations_df["conn_ok"] = conn_ok
    stations_df["in_range"] = in_range

    eligible = stations_df[is_working & is_open & conn_ok & in_range].copy()
    if eligible.empty:
        working_conn = stations_df[is_working & is_open & conn_ok]
        nearest_km = float(working_conn["road_km"].min()) if not working_conn.empty else None
        return {
            "city": city,
            "user_lat": round(float(user_lat), 5),
            "user_lon": round(float(user_lon), 5),
            "battery_pct": float(battery_pct),
            "range_km": round(max_range_km, 1),
            "connector": connector,
            "mode": mode,
            "hour": int(hour),
            "recommendations": [],
            "nearest_compatible_road_km": round(nearest_km, 2) if nearest_km is not None else None,
            "message": "No working, open, compatible station is within your remaining battery range.",
            "is_simulated": True,
        }

    # Predict SIMULATED wait using our trained Random Forest
    waits_df = predict_station_waits(
        city=city,
        failed_ids=failed_set,
        hour=hour,
        scenario=scenario,
        stations_override=stations_df,
    )
    eligible = eligible.merge(waits_df[["Station ID", "predicted_wait_min"]], on="Station ID", how="left")
    eligible["predicted_wait_min"] = eligible["predicted_wait_min"].fillna(0.0)

    # Drive, charge, and cost calculations using config.py SIMULATED assumptions
    eligible["drive_min"] = np.round((eligible["road_km"] / config.AVG_CITY_SPEED_KMH) * 60.0, 1)

    pct_to_add = max(0.0, config.TARGET_SOC_PCT - float(battery_pct))
    kwh_added = config.ASSUMED_BATTERY_KWH * (pct_to_add / 100.0)
    effective_kw = np.minimum(
        eligible["Charging Capacity (kW)"].to_numpy(dtype=float),
        config.MAX_VEHICLE_CHARGE_KW,
    )
    charge_min = (kwh_added / np.maximum(effective_kw, 1.0)) * 60.0
    eligible["kwh_added"] = round(kwh_added, 2)
    eligible["effective_kw"] = effective_kw
    eligible["charge_min"] = np.round(charge_min, 1)
    eligible["total_min"] = np.round(
        eligible["drive_min"] + eligible["predicted_wait_min"] + eligible["charge_min"], 1
    )
    eligible["estimated_cost_usd"] = np.round(kwh_added * eligible["Cost (USD/kWh)"], 2)

    if mode == "Fastest":
        ranked = eligible.sort_values(["total_min", "road_km"], ascending=[True, True])
    elif mode == "Cheapest":
        ranked = eligible.sort_values(["estimated_cost_usd", "total_min"], ascending=[True, True])
    elif mode == "Greenest":
        eligible["is_green"] = (eligible["Renewable Energy Source"] == "Yes").astype(int)
        ranked = eligible.sort_values(["is_green", "total_min"], ascending=[False, True])
    else:  # Most Reliable
        ranked = eligible.sort_values(["reliability_score", "total_min"], ascending=[False, True])

    top = ranked.head(top_k).copy()
    top["reason"] = top.apply(lambda r: _build_reason(r, mode), axis=1)

    keep_cols = [
        "Station ID",
        "Station Operator",
        "Address",
        "Latitude",
        "Longitude",
        "Connector Types",
        "Charging Capacity (kW)",
        "effective_kw",
        "Availability",
        "Cost (USD/kWh)",
        "Renewable Energy Source",
        "Parking Spots",
        "straight_km",
        "road_km",
        "drive_min",
        "predicted_wait_min",
        "charge_min",
        "total_min",
        "kwh_added",
        "estimated_cost_usd",
        "reliability_score",
        "risk_badge",
        "ac_high_kw_flag",
        "reason",
    ]

    return {
        "city": city,
        "user_lat": round(float(user_lat), 5),
        "user_lon": round(float(user_lon), 5),
        "battery_pct": float(battery_pct),
        "range_km": round(max_range_km, 1),
        "connector": connector,
        "mode": mode,
        "hour": int(hour),
        "eligible_count": int(len(eligible)),
        "recommendations": top[keep_cols].to_dict(orient="records"),
        "is_simulated": True,
    }


if __name__ == "__main__":
    print("=== PHASE 5 ROUTE AGENT TEST (MUMBAI, 12% BATTERY, CCS, HOUR=17, SIMULATED) ===")
    for m in VALID_MODES:
        res = recommend_top_stations(city="Mumbai", battery_pct=12.0, connector="CCS", mode=m, hour=17)
        print(f"\n--- Mode: {m} (eligible stations in range: {res.get('eligible_count', 0)}) ---")
        for i, rec in enumerate(res["recommendations"], 1):
            print(
                f"  #{i} {rec['Station ID']} | {rec['road_km']} km | "
                f"total {rec['total_min']}m (drive {rec['drive_min']}m + SIM wait {rec['predicted_wait_min']}m + charge {rec['charge_min']}m) | "
                f"${rec['estimated_cost_usd']} | rel {rec['reliability_score']} ({rec['risk_badge']})"
            )
            print(f"      Reason: {rec['reason']}")
