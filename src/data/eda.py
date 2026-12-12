"""Phase 1: Exploratory Data Analysis, fact verification, data cleaning, and EDA charts."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.geo import haversine_km

# Avoid AppData/Local/matplotlib permission warnings in sandboxed environments
os.environ.setdefault("MPLCONFIGDIR", str(config.ARTIFACTS_DIR / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def compute_reliability_score(df: pd.DataFrame) -> pd.Series:
    """Compute heuristic 0-100 reliability score from age, maintenance frequency, and rating."""
    age = (config.CURRENT_YEAR - df["Installation Year"]).clip(lower=0)
    age_term = config.RELIABILITY_AGE_WEIGHT * (1.0 - age / config.RELIABILITY_MAX_AGE_YEARS).clip(0.0, 1.0)
    maint_factor = df["Maintenance Frequency"].map(config.MAINTENANCE_SCORES).fillna(0.2)
    maint_term = config.RELIABILITY_MAINT_WEIGHT * maint_factor
    rating_term = config.RELIABILITY_RATING_WEIGHT * (
        (df["Reviews (Rating)"] - config.RATING_BASELINE) / config.RATING_SPAN
    ).clip(0.0, 1.0)
    return (age_term + maint_term + rating_term).round(2)


def assign_risk_badge(reliability: pd.Series) -> pd.Series:
    """Map reliability score (0-100) to Low / Medium / High failure risk badge."""
    # High reliability (>= 65) -> Low risk; 40-65 -> Medium risk; < 40 -> High risk
    return pd.Series(
        np.where(reliability >= 65.0, "Low", np.where(reliability >= 40.0, "Medium", "High")),
        index=reliability.index,
    )


def parse_city(address: str) -> str:
    """Extract city name as text after the last comma in Address."""
    return str(address).rsplit(",", 1)[-1].strip()


def clean_and_flag(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the dataset with diagnostic flags without altering raw values."""
    df = raw_df.copy()
    df["is_fake_city"] = df["Address"].str.contains(r"Random Rd,\s*City\s+\d+", regex=True, na=False)
    df["city"] = np.where(df["is_fake_city"], "FAKE_SYNTHETIC", df["Address"].apply(parse_city))
    df["is_ac_charger"] = df["Charger Type"].str.startswith("AC", na=False)
    df["ac_high_kw_flag"] = df["is_ac_charger"] & (df["Charging Capacity (kW)"] > 22)
    df["age_years"] = (config.CURRENT_YEAR - df["Installation Year"]).clip(lower=0)
    df["reliability_score"] = compute_reliability_score(df)
    df["risk_badge"] = assign_risk_badge(df["reliability_score"])
    return df


def verify_usage_unpredictability(df_clean: pd.DataFrame) -> dict:
    """Run 5-fold CV Random Forest predicting Usage Stats from other station columns."""
    feature_cols_num = [
        "Latitude",
        "Longitude",
        "Cost (USD/kWh)",
        "Distance to City (km)",
        "Charging Capacity (kW)",
        "Installation Year",
        "Reviews (Rating)",
        "Parking Spots",
    ]
    feature_cols_cat = [
        "Charger Type",
        "Availability",
        "Station Operator",
        "Renewable Energy Source",
        "Maintenance Frequency",
    ]
    X = df_clean[feature_cols_num + feature_cols_cat]
    y = df_clean["Usage Stats (avg users/day)"]

    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", feature_cols_num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), feature_cols_cat),
        ]
    )
    rf = RandomForestRegressor(n_estimators=80, max_depth=10, random_state=42, n_jobs=-1)
    pipe = Pipeline([("pre", pre), ("rf", rf)])
    scores = cross_val_score(pipe, X, y, cv=5, scoring="r2")
    return {
        "usage_min": int(y.min()),
        "usage_max": int(y.max()),
        "usage_mean": round(float(y.mean()), 2),
        "usage_std": round(float(y.std()), 2),
        "rf_5fold_r2_scores": [round(float(s), 4) for s in scores],
        "rf_5fold_r2_mean": round(float(scores.mean()), 4),
        "rf_5fold_r2_min": round(float(scores.min()), 4),
        "rf_5fold_r2_max": round(float(scores.max()), 4),
    }


def compute_city_geometry_stats(city_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-city station counts and distance from mean city centre."""
    rows = []
    for city, grp in city_df.groupby("city"):
        mean_lat = grp["Latitude"].mean()
        mean_lon = grp["Longitude"].mean()
        dists = haversine_km(grp["Latitude"].to_numpy(), grp["Longitude"].to_numpy(), mean_lat, mean_lon)
        rows.append(
            {
                "city": city,
                "station_count": int(len(grp)),
                "centre_lat": round(float(mean_lat), 5),
                "centre_lon": round(float(mean_lon), 5),
                "median_dist_centre_km": round(float(np.median(dists)), 2),
                "max_dist_centre_km": round(float(np.max(dists)), 2),
                "median_csv_dist_km": round(float(grp["Distance to City (km)"].median()), 2),
                "max_csv_dist_km": round(float(grp["Distance to City (km)"].max()), 2),
                "total_spots": int(grp["Parking Spots"].sum()),
                "total_daily_usage": int(grp["Usage Stats (avg users/day)"].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("station_count", ascending=False).reset_index(drop=True)


def generate_eda_charts(df_clean: pd.DataFrame, city_df: pd.DataFrame, city_stats: pd.DataFrame) -> list[str]:
    """Generate clean, labeled EDA charts in artifacts/charts/."""
    config.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved = []

    # 1. Stations per real city
    fig, ax = plt.subplots(figsize=(10, 5))
    order = city_stats.sort_values("station_count", ascending=True)
    ax.barh(order["city"], order["station_count"], color="#1f77b4")
    ax.set_title("Real-City Stations (4,500 rows across 15 cities; 500 synthetic 'Random Rd' excluded)")
    ax.set_xlabel("Number of Stations")
    for idx, val in enumerate(order["station_count"]):
        ax.text(val + 3, idx, str(val), va="center", fontsize=9)
    plt.tight_layout()
    p1 = config.CHARTS_DIR / "01_stations_per_city.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Usage Stats near-uniform distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(df_clean["Usage Stats (avg users/day)"], bins=18, color="#2ca02c", edgecolor="white")
    ax.set_title("Usage Stats (avg users/day): Nearly Uniform 10-100 (Unpredictable from Features)")
    ax.set_xlabel("Usage Stats (avg users/day)")
    ax.set_ylabel("Station Count")
    plt.tight_layout()
    p2 = config.CHARTS_DIR / "02_usage_distribution.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Charger Type vs Charging Capacity (kW) anomaly
    fig, ax = plt.subplots(figsize=(9, 5))
    ct = pd.crosstab(df_clean["Charger Type"], df_clean["Charging Capacity (kW)"])
    ct.plot(kind="bar", ax=ax, colormap="viridis")
    ax.set_title("Charger Type vs Charging Capacity (kW) — 2,595 'AC' Rows Have >22 kW (Flagged)")
    ax.set_xlabel("Charger Type")
    ax.set_ylabel("Station Count")
    plt.xticks(rotation=15)
    plt.tight_layout()
    p3 = config.CHARTS_DIR / "03_charger_type_vs_kw.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Distance from city centre across the 15 cities
    fig, ax = plt.subplots(figsize=(10, 5))
    city_order = city_stats["city"].tolist()
    city_dists = []
    for c in city_order:
        grp = city_df[city_df["city"] == c]
        d = haversine_km(
            grp["Latitude"].to_numpy(),
            grp["Longitude"].to_numpy(),
            grp["Latitude"].mean(),
            grp["Longitude"].mean(),
        )
        city_dists.append(d)
    ax.boxplot(city_dists, tick_labels=city_order, orientation="vertical")
    ax.set_title("Distance from Mean City Centre (km) Across 15 Cities")
    ax.set_ylabel("Distance from City Centre (km)")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    p4 = config.CHARTS_DIR / "04_distance_from_centre.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(str(p4))

    return saved


def run_eda() -> dict:
    """Execute full Phase 1 EDA, verify facts, save cleaned CSVs, charts, and summary JSON."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(config.RAW_CSV_PATH)
    df_clean = clean_and_flag(raw_df)
    city_df = df_clean[~df_clean["is_fake_city"]].copy().reset_index(drop=True)

    # Save cleaned files ONLY to new files (never touch original CSV)
    df_clean.to_csv(config.CLEANED_CSV_PATH, index=False)
    city_df.to_csv(config.CITY_STATIONS_CSV_PATH, index=False)

    city_stats = compute_city_geometry_stats(city_df)
    usage_check = verify_usage_unpredictability(df_clean)
    charts = generate_eda_charts(df_clean, city_df, city_stats)

    summary = {
        "raw_csv_name": config.RAW_CSV_PATH.name,
        "total_rows": int(len(raw_df)),
        "total_columns": int(len(raw_df.columns)),
        "columns": list(raw_df.columns),
        "missing_values_total": int(raw_df.isna().sum().sum()),
        "fake_city_rows": int(df_clean["is_fake_city"].sum()),
        "real_city_rows": int((~df_clean["is_fake_city"]).sum()),
        "num_real_cities": int(city_df["city"].nunique()),
        "city_count_min": int(city_stats["station_count"].min()),
        "city_count_max": int(city_stats["station_count"].max()),
        "median_dist_centre_min_km": float(city_stats["median_dist_centre_km"].min()),
        "median_dist_centre_max_km": float(city_stats["median_dist_centre_km"].max()),
        "max_dist_centre_km": float(city_stats["max_dist_centre_km"].max()),
        "csv_median_dist_min_km": float(city_stats["median_csv_dist_km"].min()),
        "csv_median_dist_max_km": float(city_stats["median_csv_dist_km"].max()),
        "csv_max_dist_km": float(city_stats["max_csv_dist_km"].max()),
        "availabilities": raw_df["Availability"].value_counts().to_dict(),
        "kw_values": sorted([int(x) for x in raw_df["Charging Capacity (kW)"].unique()]),
        "ac_rows_total": int(df_clean["is_ac_charger"].sum()),
        "ac_above_22kw_rows": int(df_clean["ac_high_kw_flag"].sum()),
        "usage_check": usage_check,
        "risk_badge_counts": df_clean["risk_badge"].value_counts().to_dict(),
        "city_stats": city_stats.to_dict(orient="records"),
        "charts": charts,
    }

    with open(config.EDA_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = run_eda()
    print("=== PHASE 1 EDA SUMMARY ===")
    print(f"Rows: {res['total_rows']}, Cols: {res['total_columns']}, Missing: {res['missing_values_total']}")
    print(f"Fake 'Random Rd' rows: {res['fake_city_rows']}, Real city rows: {res['real_city_rows']} across {res['num_real_cities']} cities")
    print(f"Stations per city range: {res['city_count_min']} - {res['city_count_max']}")
    print(f"Geo median dist from mean centre: {res['median_dist_centre_min_km']} - {res['median_dist_centre_max_km']} km (max {res['max_dist_centre_km']} km)")
    print(f"CSV 'Distance to City (km)' median range: {res['csv_median_dist_min_km']} - {res['csv_median_dist_max_km']} km (max {res['csv_max_dist_km']} km)")
    print(f"kW levels: {res['kw_values']}")
    print(f"Availabilities: {res['availabilities']}")
    print(f"AC rows > 22 kW (flagged, unchanged): {res['ac_above_22kw_rows']} / {res['ac_rows_total']}")
    print(f"Usage Stats min/max: {res['usage_check']['usage_min']}-{res['usage_check']['usage_max']}, 5-fold RF R2: {res['usage_check']['rf_5fold_r2_scores']} (mean {res['usage_check']['rf_5fold_r2_mean']})")
    print(f"Saved cleaned CSVs and {len(res['charts'])} charts.")
