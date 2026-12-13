"""Framework-agnostic data loader, derived metrics, ML merge hook, filtering, and KPI engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CURRENT_YEAR = 2026

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "Station ID",
    "Latitude",
    "Longitude",
    "Address",
    "Charger Type",
    "Cost (USD/kWh)",
    "Availability",
    "Distance to City (km)",
    "Usage Stats (avg users/day)",
    "Station Operator",
    "Charging Capacity (kW)",
    "Connector Types",
    "Installation Year",
    "Renewable Energy Source",
    "Reviews (Rating)",
    "Parking Spots",
    "Maintenance Frequency",
)

ALL_CONNECTORS: tuple[str, ...] = ("CCS", "Type 2", "CHAdeMO", "Tesla")

PERIMETER_BANDS: tuple[str, ...] = (
    "Core (0-5 km)",
    "Metro Ring (5-12 km)",
    "Outer Edge (>12 km)",
)

_ROOT_DIR = Path(__file__).resolve().parent.parent.parent
_DATA_CANDIDATES = (
    _ROOT_DIR / "detailed_ev_charging_stations.csv",
    _ROOT_DIR / "data" / "detailed_ev_charging_stations.csv",
)
DEFAULT_DATA_PATH = next((p for p in _DATA_CANDIDATES if p.exists()), _DATA_CANDIDATES[0])


@dataclass
class StationFilterParams:
    """Interactive filter specification for EV stations."""

    operators: list[str] = field(default_factory=list)
    charger_types: list[str] = field(default_factory=list)
    connectors: list[str] = field(default_factory=list)
    availabilities: list[str] = field(default_factory=list)
    renewable_only: str = "All"  # "All" | "Yes" | "No"
    cities: list[str] = field(default_factory=list)
    perimeter_band: str = "All"  # "All" | one of PERIMETER_BANDS
    distance_range_km: tuple[float, float] = (0.0, 25.0)
    max_cost_usd: float = 1.0
    exclude_anomalies: bool = False
    fragile_only: bool = False


def resolve_data_path(data_path: str | Path | None = None) -> Path:
    """Resolve explicit CSV path or auto-detect detailed_ev_charging_stations.csv."""
    if data_path is not None:
        return Path(data_path)
    for candidate in _DATA_CANDIDATES:
        if candidate.exists():
            return candidate
    return _DATA_CANDIDATES[0]


def load_raw_stations(data_path: str | Path | None = None) -> pd.DataFrame:
    """Load detailed_ev_charging_stations.csv and validate all 17 required columns."""
    path = resolve_data_path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"EV station CSV not found at {path}")
    df = pd.read_csv(path)
    missing = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    return df


def _extract_city(address_series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Derive City and synthetic Random-Rd anomaly flag from Address text."""
    addr = address_series.fillna("").astype(str)
    is_anomaly = addr.str.contains("Random Rd", case=False, regex=False) | addr.str.endswith(
        "Country"
    )
    parsed_city = addr.str.split(",").str[-1].str.strip().replace("", "Unknown")
    city = parsed_city.where(~is_anomaly, "Anomaly / Random Grid")
    return city, is_anomaly


def _assign_perimeter_band(distance_km: pd.Series) -> pd.Series:
    """Bucket Distance to City (km) into operational defense perimeter rings."""
    conditions = [
        distance_km <= 5.0,
        (distance_km > 5.0) & (distance_km <= 12.0),
        distance_km > 12.0,
    ]
    return pd.Series(
        np.select(conditions, list(PERIMETER_BANDS), default="Outer Edge (>12 km)"),
        index=distance_km.index,
    )


def derive_station_metrics(
    raw_df: pd.DataFrame,
    evacuation_mode: bool = False,
) -> pd.DataFrame:
    """Compute all derived operational, fragility, collapse-risk, and smart-routing metrics."""
    missing = [col for col in REQUIRED_RAW_COLUMNS if col not in raw_df.columns]
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")

    df = raw_df.copy()

    # Coerce key numeric columns safely while retaining raw string columns cleanly
    numeric_cols = [
        "Latitude",
        "Longitude",
        "Cost (USD/kWh)",
        "Distance to City (km)",
        "Usage Stats (avg users/day)",
        "Charging Capacity (kW)",
        "Installation Year",
        "Reviews (Rating)",
        "Parking Spots",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    city, is_anomaly = _extract_city(df["Address"])
    df["City"] = city
    df["Is Anomaly"] = is_anomaly

    df["Station Age"] = (CURRENT_YEAR - df["Installation Year"]).clip(lower=0)
    safe_spots = df["Parking Spots"].clip(lower=1)
    df["Users Per Spot"] = (df["Usage Stats (avg users/day)"] / safe_spots).round(2)

    df["Fragile Node"] = (
        (df["Maintenance Frequency"] == "Annually")
        & (df["Usage Stats (avg users/day)"] >= 80)
        & (df["Availability"] != "24/7")
    )

    df["Perimeter Band"] = _assign_perimeter_band(df["Distance to City (km)"])

    # --- Collapse Risk Score (0-100) ---
    # 1. Congestion load pressure (0-35 pts)
    congestion_risk = (df["Users Per Spot"] / 60.0).clip(0.0, 1.0) * 35.0
    # 2. Maintenance vulnerability (0-20 pts)
    maint_risk = (
        df["Maintenance Frequency"]
        .map({"Monthly": 2.0, "Quarterly": 10.0, "Annually": 20.0})
        .fillna(10.0)
    )
    # 3. Operating hours restriction (0-15 pts)
    avail_risk = (
        df["Availability"]
        .map({"24/7": 0.0, "6:00-22:00": 8.0, "9:00-18:00": 15.0})
        .fillna(8.0)
    )
    # 4. Grid blackout vulnerability when off-grid renewables are absent (0-12 pts)
    grid_risk = np.where(df["Renewable Energy Source"] == "No", 12.0, 0.0)
    # 5. Hardware age wear (0-10 pts; 2010 -> age 16 = 10 pts)
    age_risk = (df["Station Age"] / 16.0).clip(0.0, 1.0) * 10.0
    # 6. Fragile node critical compound failure surcharge (+8 pts)
    fragile_risk = np.where(df["Fragile Node"], 8.0, 0.0)

    collapse_score = congestion_risk + maint_risk + avail_risk + grid_risk + age_risk + fragile_risk
    if evacuation_mode:
        # Evacuation surge amplifies grid-bound, restricted-hours, and high-congestion risk
        evac_pressure = np.where(df["Renewable Energy Source"] == "No", 6.0, 0.0) + np.where(
            df["Availability"] != "24/7", 5.0, 0.0
        )
        collapse_score = collapse_score * 1.05 + evac_pressure

    df["Collapse Risk Score"] = collapse_score.clip(0.0, 100.0).round(1)

    # --- Smart Routing Score (0-100) ---
    # 1. Queue headroom / low congestion (0-30 pts)
    headroom_score = (1.0 - (df["Users Per Spot"] / 60.0).clip(0.0, 1.0)) * 30.0
    # 2. Charging speed capacity (0-22 pts)
    kw_score = (
        df["Charging Capacity (kW)"]
        .map({350: 22.0, 150: 16.0, 50: 9.0, 22: 5.0})
        .fillna((df["Charging Capacity (kW)"].clip(0.0, 350.0) / 350.0) * 22.0)
    )
    # 3. Blackout & 24/7 continuity resilience (0-22 pts)
    avail_score = (
        df["Availability"]
        .map({"24/7": 12.0, "6:00-22:00": 6.0, "9:00-18:00": 1.0})
        .fillna(4.0)
    )
    renewable_score = np.where(df["Renewable Energy Source"] == "Yes", 10.0, 0.0)
    # 4. Reliability & Maintenance score (0-14 pts)
    rating_score = ((df["Reviews (Rating)"].clip(3.0, 5.0) - 3.0) / 2.0) * 8.0
    maint_score = (
        df["Maintenance Frequency"]
        .map({"Monthly": 6.0, "Quarterly": 3.5, "Annually": 0.5})
        .fillna(3.0)
    )
    # 5. Cost efficiency (0-12 pts; lower cost earns higher score)
    cost_score = ((0.50 - df["Cost (USD/kWh)"].clip(0.10, 0.50)) / 0.40) * 12.0
    # 6. Fragile node routing penalty (-12 pts)
    fragile_penalty = np.where(df["Fragile Node"], 12.0, 0.0)

    routing_score = (
        headroom_score
        + kw_score
        + avail_score
        + renewable_score
        + rating_score
        + maint_score
        + cost_score
        - fragile_penalty
    )
    if evacuation_mode:
        # In doomsday evacuation, penalize restricted & grid-bound nodes and reward renewables/24-7
        routing_score = (
            routing_score
            + np.where(df["Renewable Energy Source"] == "Yes", 5.0, -5.0)
            + np.where(df["Availability"] == "24/7", 4.0, -4.0)
        )

    df["Smart Routing Score"] = routing_score.clip(0.0, 100.0).round(1)
    df["ML Prediction"] = np.nan
    df["Has ML Prediction"] = False
    return df


def load_and_enrich_stations(
    data_path: str | Path | None = None,
    evacuation_mode: bool = False,
) -> pd.DataFrame:
    """Convenience loader returning the full enriched stations DataFrame."""
    raw_df = load_raw_stations(data_path=data_path)
    return derive_station_metrics(raw_df, evacuation_mode=evacuation_mode)


def attach_ml_predictions(
    stations_df: pd.DataFrame,
    predictions: pd.DataFrame | str | Path | None,
    station_id_col: str = "Station ID",
    prediction_col: str | None = None,
    blend_weight: float = 0.0,
    higher_prediction_is_worse: bool = True,
) -> pd.DataFrame:
    """External ML prediction hook: left-merge predictions onto enriched stations by Station ID.

    Parameters
    ----------
    stations_df:
        Enriched station DataFrame from ``derive_station_metrics``.
    predictions:
        DataFrame or CSV path containing ``station_id_col`` and at least one numeric prediction column.
        If None or empty, returns a copy unchanged with ML Prediction columns intact.
    station_id_col:
        Column name holding station IDs in ``predictions`` (matches ``Station ID`` in ``stations_df``).
    prediction_col:
        Explicit column in ``predictions`` to import. When None, selects the first numeric column
        matching common prediction names (``prediction``, ``predicted``, ``wait``, ``doom_score``)
        or the first non-ID numeric column.
    blend_weight:
        Optional blend factor in ``[0.0, 1.0]`` adjusting ``Smart Routing Score`` using min-max
        normalized ML predictions. Default ``0.0`` attaches ``ML Prediction`` cleanly without
        mutating base scores.
    higher_prediction_is_worse:
        When blending into ``Smart Routing Score``, True treats larger ML values as higher risk/wait
        (penalizing routing score); False treats larger ML values as higher routing desirability.
    """
    df = stations_df.copy()
    if predictions is None:
        return df

    if isinstance(predictions, (str, Path)):
        pred_path = Path(predictions)
        if not pred_path.exists():
            raise FileNotFoundError(f"ML predictions file not found at {pred_path}")
        pred_df = pd.read_csv(pred_path)
    else:
        pred_df = predictions.copy()

    if pred_df.empty:
        return df

    # Auto-resolve Station ID column case-insensitively if needed
    if station_id_col not in pred_df.columns:
        alt_id = next(
            (c for c in pred_df.columns if c.lower().replace("_", " ") == "station id"),
            None,
        )
        if alt_id is None:
            raise ValueError(f"Predictions table missing station ID column '{station_id_col}'")
        station_id_col = alt_id

    if prediction_col is None:
        numeric_candidates = [
            c
            for c in pred_df.columns
            if c != station_id_col and pd.api.types.is_numeric_dtype(pred_df[c])
        ]
        if not numeric_candidates:
            raise ValueError("Predictions table contains no numeric prediction columns.")
        preferred = [
            c
            for c in numeric_candidates
            if any(k in c.lower() for k in ("predict", "wait", "doom", "score", "risk", "demand"))
        ]
        prediction_col = preferred[0] if preferred else numeric_candidates[0]
    elif prediction_col not in pred_df.columns:
        raise ValueError(f"Prediction column '{prediction_col}' not found in predictions table.")

    deduped = (
        pred_df[[station_id_col, prediction_col]]
        .dropna(subset=[station_id_col])
        .drop_duplicates(subset=[station_id_col], keep="last")
        .rename(columns={station_id_col: "Station ID", prediction_col: "_ml_pred_value"})
    )

    merged = df.merge(deduped, on="Station ID", how="left")
    has_pred = merged["_ml_pred_value"].notna()
    merged["ML Prediction"] = merged["_ml_pred_value"].round(3)
    merged["Has ML Prediction"] = has_pred
    merged = merged.drop(columns=["_ml_pred_value"])

    weight = float(np.clip(blend_weight, 0.0, 1.0))
    if weight > 0.0 and has_pred.any():
        vals = merged.loc[has_pred, "ML Prediction"].astype(float)
        vmin, vmax = float(vals.min()), float(vals.max())
        if vmax > vmin:
            norm = (vals - vmin) / (vmax - vmin)
        else:
            norm = pd.Series(0.5, index=vals.index)
        ml_routing_component = ((1.0 - norm) if higher_prediction_is_worse else norm) * 100.0
        merged.loc[has_pred, "Smart Routing Score"] = (
            (1.0 - weight) * merged.loc[has_pred, "Smart Routing Score"]
            + weight * ml_routing_component
        ).clip(0.0, 100.0).round(1)

    return merged


def apply_station_filters(df: pd.DataFrame, filters: StationFilterParams) -> pd.DataFrame:
    """Apply dashboard interactive filters without modifying the source DataFrame."""
    mask = pd.Series(True, index=df.index)

    if filters.operators:
        mask &= df["Station Operator"].isin(filters.operators)
    if filters.charger_types:
        mask &= df["Charger Type"].isin(filters.charger_types)
    if filters.connectors:
        conn_series = df["Connector Types"].fillna("").astype(str)
        conn_mask = pd.Series(False, index=df.index)
        for token in filters.connectors:
            conn_mask |= conn_series.str.contains(token, case=False, regex=False)
        mask &= conn_mask
    if filters.availabilities:
        mask &= df["Availability"].isin(filters.availabilities)
    if filters.renewable_only in ("Yes", "No"):
        mask &= df["Renewable Energy Source"] == filters.renewable_only
    if filters.cities:
        mask &= df["City"].isin(filters.cities)
    if filters.perimeter_band and filters.perimeter_band != "All":
        mask &= df["Perimeter Band"] == filters.perimeter_band

    d_min, d_max = filters.distance_range_km
    mask &= (df["Distance to City (km)"] >= float(d_min)) & (
        df["Distance to City (km)"] <= float(d_max)
    )
    mask &= df["Cost (USD/kWh)"] <= float(filters.max_cost_usd)

    if filters.exclude_anomalies and "Is Anomaly" in df.columns:
        mask &= ~df["Is Anomaly"]
    if filters.fragile_only and "Fragile Node" in df.columns:
        mask &= df["Fragile Node"]

    return df.loc[mask].copy()


def compute_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute top-level KPI telemetry metrics for the active filtered subset."""
    total = int(len(df))
    if total == 0:
        return {
            "total_stations": 0,
            "avg_daily_users": 0.0,
            "avg_users_per_spot": 0.0,
            "grid_bound_share_pct": 0.0,
            "avg_cost_usd": 0.0,
            "avg_routing_score": 0.0,
            "avg_collapse_risk": 0.0,
            "fragile_nodes_count": 0,
            "fragile_share_pct": 0.0,
        }

    fragile_count = int(df["Fragile Node"].sum())
    grid_bound_pct = float((df["Renewable Energy Source"] == "No").mean() * 100.0)
    return {
        "total_stations": total,
        "avg_daily_users": round(float(df["Usage Stats (avg users/day)"].mean()), 1),
        "avg_users_per_spot": round(float(df["Users Per Spot"].mean()), 2),
        "grid_bound_share_pct": round(grid_bound_pct, 1),
        "avg_cost_usd": round(float(df["Cost (USD/kWh)"].mean()), 3),
        "avg_routing_score": round(float(df["Smart Routing Score"].mean()), 1),
        "avg_collapse_risk": round(float(df["Collapse Risk Score"].mean()), 1),
        "fragile_nodes_count": fragile_count,
        "fragile_share_pct": round(fragile_count / total * 100.0, 1),
    }
