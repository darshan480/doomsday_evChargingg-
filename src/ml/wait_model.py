"""Phase 4: Simulation-derived wait-time predictor (RandomForestRegressor).

IMPORTANT: This model learns from our SIMULATED nearest-routing outputs,
NOT from real-world charger session timestamps or measured queue waits.
"""

import json
import zlib
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

import config
from src.geo import haversine_matrix_km
from src.sim.simulator import (
    VALID_SCENARIOS,
    _load_all_city_stations,
    compute_station_slots,
    run_scenario,
)

FEATURE_COLUMNS = [
    "spots",
    "slots",
    "kw",
    "dist_centre_km",
    "dist_nearest_station_km",
    "stations_within_2km",
    "spots_within_2km",
    "city_demand",
    "city_spots",
]


def extract_working_station_features(
    stations_df: pd.DataFrame,
    working_mask: np.ndarray,
    city_demand: float,
) -> pd.DataFrame:
    """Compute knowable station & network features for working stations without running simulation."""
    w_idx = np.where(working_mask)[0]
    if len(w_idx) == 0:
        return pd.DataFrame(columns=["station_id"] + FEATURE_COLUMNS)

    w_df = stations_df.iloc[w_idx].copy().reset_index(drop=True)
    # City centre from all stations in the city (fixed city geography)
    centre_lat = float(stations_df["Latitude"].mean())
    centre_lon = float(stations_df["Longitude"].mean())

    w_lats = w_df["Latitude"].to_numpy(dtype=float)
    w_lons = w_df["Longitude"].to_numpy(dtype=float)
    spots = w_df["Parking Spots"].to_numpy(dtype=float)
    slots = compute_station_slots(spots.astype(int), config.RUSH_WINDOW_MIN, config.SESSION_MIN).astype(float)
    kw = w_df["Charging Capacity (kW)"].to_numpy(dtype=float)

    dist_centre = haversine_matrix_km(
        w_lats, w_lons, np.array([centre_lat]), np.array([centre_lon])
    )[:, 0]

    pairwise = haversine_matrix_km(w_lats, w_lons, w_lats, w_lons)
    np.fill_diagonal(pairwise, np.inf)

    if len(w_idx) > 1:
        dist_nearest = np.min(pairwise, axis=1)
    else:
        dist_nearest = np.full(len(w_idx), 20.0)

    within_2km = pairwise <= config.ML_NEIGHBOR_RADIUS_KM
    stations_2km = np.sum(within_2km, axis=1).astype(float)
    spots_2km = (within_2km @ spots).astype(float)
    city_spots = float(np.sum(spots))

    return pd.DataFrame(
        {
            "station_id": w_df["Station ID"].to_numpy(),
            "spots": spots,
            "slots": slots,
            "kw": kw,
            "dist_centre_km": np.round(dist_centre, 4),
            "dist_nearest_station_km": np.round(dist_nearest, 4),
            "stations_within_2km": stations_2km,
            "spots_within_2km": spots_2km,
            "city_demand": float(city_demand),
            "city_spots": city_spots,
        }
    )


def generate_training_dataset(seeds_per_combo: int = 3) -> pd.DataFrame:
    """Generate simulated station-level wait rows across all 15 cities x 5 scenarios."""
    all_stations = _load_all_city_stations()
    cities = sorted(all_stations["city"].unique().tolist())
    rng = np.random.default_rng(config.ML_RANDOM_STATE)

    rows = []
    for city in cities:
        city_st = all_stations[all_stations["city"] == city].reset_index(drop=True)
        for scenario in VALID_SCENARIOS:
            for s in range(seeds_per_combo):
                arrival_share = float(rng.uniform(*config.ML_ARRIVAL_SHARE_RANGE))
                seed = int(zlib.crc32(f"{city}|{scenario}|{s}".encode("utf-8")))
                sim_res = run_scenario(
                    city=city,
                    scenario=scenario,
                    policy="nearest",
                    seed=seed,
                    params={"arrival_share": arrival_share},
                    return_details=True,
                )
                st_out = sim_res["stations_df"]
                dr_out = sim_res["drivers_df"]
                working_mask = (~st_out["failed"].to_numpy(dtype=bool)) & (
                    st_out["open_at_start"].to_numpy(dtype=bool)
                )

                feat_df = extract_working_station_features(
                    city_st, working_mask, city_demand=float(sim_res["n_drivers"])
                )
                # Target: mean wait at each working station (turned-away drivers already = 60 min)
                station_waits = (
                    dr_out.dropna(subset=["assigned_station_id"])
                    .groupby("assigned_station_id")["wait_min"]
                    .mean()
                )
                feat_df["target_wait_min"] = (
                    feat_df["station_id"].map(station_waits).fillna(0.0).astype(float)
                )
                feat_df["city"] = city
                feat_df["scenario"] = scenario
                feat_df["arrival_share"] = round(arrival_share, 4)
                rows.append(feat_df)

    df = pd.concat(rows, ignore_index=True)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.SIM_TRAINING_CSV_PATH, index=False)
    return df


def train_and_evaluate(seeds_per_combo: int = 3) -> dict:
    """Train RandomForestRegressor on 12 cities and evaluate on held-out Mumbai, Berlin, Toronto."""
    df = generate_training_dataset(seeds_per_combo=seeds_per_combo)

    holdout_set = set(config.ML_HOLDOUT_CITIES)
    test_mask = df["city"].isin(holdout_set)
    train_df = df[~test_mask].reset_index(drop=True)
    test_df = df[test_mask].reset_index(drop=True)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["target_wait_min"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["target_wait_min"]

    model = RandomForestRegressor(
        n_estimators=120,
        max_depth=16,
        min_samples_leaf=5,
        random_state=config.ML_RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    train_mean = float(y_train.mean())
    baseline_preds = np.full(len(y_test), train_mean)

    mae = float(mean_absolute_error(y_test, preds))
    baseline_mae = float(mean_absolute_error(y_test, baseline_preds))
    r2 = float(r2_score(y_test, preds))

    importances = {
        col: round(float(imp), 4)
        for col, imp in sorted(
            zip(FEATURE_COLUMNS, model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.WAIT_MODEL_PATH)

    metrics = {
        "note": "SIMULATED: Model learns our nearest-routing simulation, NOT real-world waits.",
        "holdout_cities": list(config.ML_HOLDOUT_CITIES),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "features": FEATURE_COLUMNS,
        "train_mean_wait_min": round(train_mean, 3),
        "test_mae_min": round(mae, 3),
        "baseline_mean_guess_mae_min": round(baseline_mae, 3),
        "test_r2": round(r2, 4),
        "feature_importances": importances,
    }
    with open(config.WAIT_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    m = train_and_evaluate(seeds_per_combo=3)
    print("=== PHASE 4: WAIT PREDICTOR (SIMULATED TARGET) ===")
    print(f"Train rows: {m['train_rows']} (12 cities) | Test rows: {m['test_rows']} (Holdout: {m['holdout_cities']})")
    print(f"Test MAE: {m['test_mae_min']:.2f} min vs Baseline Mean-Guess MAE: {m['baseline_mean_guess_mae_min']:.2f} min")
    print(f"Test R2: {m['test_r2']:.4f}")
    print(f"Top features: {list(m['feature_importances'].items())[:5]}")
    print(f"Note: {m['note']}")
