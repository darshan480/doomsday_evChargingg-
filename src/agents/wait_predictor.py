"""Wait predictor agent wrapping the trained Random Forest model (SIMULATED waits)."""

from functools import lru_cache
import joblib
import numpy as np
import pandas as pd

import config
from src.ml.wait_model import (
    FEATURE_COLUMNS,
    extract_working_station_features,
    train_and_evaluate,
)
from src.sim.simulator import get_city_stations, is_open_at_hour


@lru_cache(maxsize=1)
def _load_wait_model():
    """Load the trained RandomForestRegressor (or train if artifact is missing)."""
    if not config.WAIT_MODEL_PATH.exists():
        train_and_evaluate(seeds_per_combo=3)
    return joblib.load(config.WAIT_MODEL_PATH)


def predict_station_waits(
    city: str,
    failed_ids: set[str] | None = None,
    hour: int = config.RUSH_START_HOUR,
    arrival_share: float = config.ARRIVAL_SHARE,
    scenario: str = "normal",
    stations_override: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Predict SIMULATED expected wait (minutes) for every working, open station in a city."""
    stations_df = (
        stations_override.copy().reset_index(drop=True)
        if stations_override is not None
        else get_city_stations(city)
    )
    failed_set = set(failed_ids or [])
    is_failed = stations_df["Station ID"].isin(failed_set).to_numpy(dtype=bool)
    is_open = is_open_at_hour(stations_df["Availability"], hour)
    working_mask = (~is_failed) & is_open

    demand = float(stations_df["Usage Stats (avg users/day)"].sum()) * float(arrival_share)
    if scenario in ("evacuation", "combined"):
        demand *= config.EVAC_SURGE

    feat_df = extract_working_station_features(stations_df, working_mask, city_demand=demand)
    if feat_df.empty:
        return pd.DataFrame(columns=["Station ID", "predicted_wait_min", "is_simulated"])

    model = _load_wait_model()
    preds = np.clip(model.predict(feat_df[FEATURE_COLUMNS]), 0.0, float(config.MAX_WAIT_MIN))
    return pd.DataFrame(
        {
            "Station ID": feat_df["station_id"],
            "predicted_wait_min": np.round(preds, 1),
            "is_simulated": True,
        }
    )


def summarize_city_waits(
    city: str,
    failed_ids: set[str] | None = None,
    hour: int = config.RUSH_START_HOUR,
    scenario: str = "normal",
) -> dict:
    """Return city-level summary of SIMULATED predicted waits for chatbot/agent use."""
    waits_df = predict_station_waits(city=city, failed_ids=failed_ids, hour=hour, scenario=scenario)
    if waits_df.empty:
        return {
            "city": city,
            "working_open_stations": 0,
            "mean_wait_min": None,
            "max_wait_min": None,
            "low_wait_stations": [],
            "is_simulated": True,
        }
    st_df = get_city_stations(city)[["Station ID", "Address", "Parking Spots", "Charging Capacity (kW)"]]
    merged = waits_df.merge(st_df, on="Station ID", how="left").sort_values("predicted_wait_min")
    return {
        "city": city,
        "working_open_stations": int(len(merged)),
        "mean_wait_min": round(float(merged["predicted_wait_min"].mean()), 1),
        "p95_wait_min": round(float(np.percentile(merged["predicted_wait_min"], 95)), 1),
        "low_wait_stations": merged.head(5).to_dict(orient="records"),
        "high_wait_stations": merged.tail(5).sort_values("predicted_wait_min", ascending=False).to_dict(orient="records"),
        "is_simulated": True,
    }
