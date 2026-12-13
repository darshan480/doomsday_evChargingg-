"""Phase 0: Dataset audit, validation flags, cleaned CSV export, and Mumbai demo subset."""

import json
import numpy as np
import pandas as pd

from backend.core import config


def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: float, lon2: float) -> np.ndarray:
    r = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def extract_city(address: str) -> str:
    """Return text after the last comma in Address."""
    return str(address).rsplit(",", 1)[-1].strip()


def run_dataset_audit() -> dict:
    """Inspect raw CSV, compute quality checks, and save processed files without altering raw CSV."""
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(config.RAW_CSV_PATH)
    df = raw_df.copy()

    # 1. Schema, missing values, duplicates
    missing_by_col = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    duplicate_rows = int(df.duplicated().sum())
    duplicate_station_ids = int(df["Station ID"].duplicated().sum())

    # 2. Coordinate range validation
    valid_lat = df["Latitude"].between(-90.0, 90.0)
    valid_lon = df["Longitude"].between(-180.0, 180.0)
    invalid_coord_rows = int((~(valid_lat & valid_lon)).sum())

    # 3. Suspicious synthetic locations ("Random Rd, City N")
    df["flag_synthetic_random_city"] = df["Address"].str.contains(
        r"Random Rd,\s*City\s+\d+", regex=True, na=False
    )
    df["city"] = np.where(
        df["flag_synthetic_random_city"],
        "Synthetic_Random_City",
        df["Address"].apply(extract_city),
    )

    # 4. City-coordinate consistency check (distance from city's median coordinate)
    df["dist_from_city_median_km"] = np.nan
    real_mask = ~df["flag_synthetic_random_city"]
    for city_name, idx in df[real_mask].groupby("city").groups.items():
        sub = df.loc[idx]
        med_lat = float(sub["Latitude"].median())
        med_lon = float(sub["Longitude"].median())
        dists = _haversine_km(sub["Latitude"].to_numpy(), sub["Longitude"].to_numpy(), med_lat, med_lon)
        df.loc[idx, "dist_from_city_median_km"] = np.round(dists, 2)

    df["flag_geo_outlier"] = real_mask & (df["dist_from_city_median_km"] > 25.0)

    # 5. Physically inconsistent charger-type vs kW capacity flags (flag only, never alter raw)
    is_ac = df["Charger Type"].str.startswith("AC", na=False)
    is_dc_fast = df["Charger Type"].eq("DC Fast Charger")
    df["flag_ac_above_22kw"] = is_ac & (df["Charging Capacity (kW)"] > 22)
    df["flag_dc_low_kw"] = is_dc_fast & (df["Charging Capacity (kW)"] <= 22)

    # 6. Derived non-destructive metadata
    df["station_age_years"] = (config.CURRENT_YEAR - df["Installation Year"]).clip(lower=0)
    df["has_renewable"] = df["Renewable Energy Source"].eq("Yes")
    df["connector_list"] = df["Connector Types"].astype(str)
    df["is_verified_live_status"] = False  # Honest flag: dataset has no real-time feed

    # Save cleaned dataset and Mumbai demonstration subset
    df.to_csv(config.CLEANED_STATIONS_PATH, index=False)
    mumbai_df = df[(df["city"] == "Mumbai") & (~df["flag_synthetic_random_city"])].copy()
    mumbai_df.to_csv(config.MUMBAI_STATIONS_PATH, index=False)

    # Categorical distributions
    categorical_distributions = {
        col: {str(k): int(v) for k, v in df[col].value_counts().items()}
        for col in [
            "Charger Type",
            "Availability",
            "Station Operator",
            "Charging Capacity (kW)",
            "Renewable Energy Source",
            "Maintenance Frequency",
        ]
    }

    city_counts = {
        str(k): int(v)
        for k, v in df[real_mask]["city"].value_counts().sort_index().items()
    }

    report = {
        "source_file": str(config.RAW_CSV_PATH.name),
        "dataset_nature_notice": (
            "Dataset appears synthetic/demonstration-oriented. It contains static metadata only "
            "(no timestamps, real queues, live outages, or road networks). Records are flagged, never altered."
        ),
        "record_count": int(len(df)),
        "column_count": int(len(raw_df.columns)),
        "columns": list(raw_df.columns),
        "missing_values_total": int(sum(missing_by_col.values())),
        "missing_by_column": missing_by_col,
        "duplicate_rows": duplicate_rows,
        "duplicate_station_ids": duplicate_station_ids,
        "invalid_coordinate_rows": invalid_coord_rows,
        "latitude_range": [float(df["Latitude"].min()), float(df["Latitude"].max())],
        "longitude_range": [float(df["Longitude"].min()), float(df["Longitude"].max())],
        "synthetic_random_city_rows": int(df["flag_synthetic_random_city"].sum()),
        "validated_real_city_rows": int(real_mask.sum()),
        "real_city_count": int(df[real_mask]["city"].nunique()),
        "mumbai_demo_rows": int(len(mumbai_df)),
        "geo_outlier_rows_gt_25km": int(df["flag_geo_outlier"].sum()),
        "ac_above_22kw_rows": int(df["flag_ac_above_22kw"].sum()),
        "dc_fast_at_or_below_22kw_rows": int(df["flag_dc_low_kw"].sum()),
        "city_station_counts": city_counts,
        "categorical_distributions": categorical_distributions,
        "numeric_summary": {
            col: {
                "min": round(float(df[col].min()), 2),
                "median": round(float(df[col].median()), 2),
                "mean": round(float(df[col].mean()), 2),
                "max": round(float(df[col].max()), 2),
            }
            for col in [
                "Cost (USD/kWh)",
                "Distance to City (km)",
                "Usage Stats (avg users/day)",
                "Charging Capacity (kW)",
                "Installation Year",
                "Reviews (Rating)",
                "Parking Spots",
            ]
        },
    }

    with open(config.QUALITY_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    rep = run_dataset_audit()
    print("=== EVORA PHASE 0 DATASET AUDIT ===")
    print(f"Records: {rep['record_count']} | Cols: {rep['column_count']} | Missing: {rep['missing_values_total']}")
    print(f"Duplicates: rows={rep['duplicate_rows']}, station_ids={rep['duplicate_station_ids']}, invalid_coords={rep['invalid_coordinate_rows']}")
    print(f"Synthetic Random Rd rows: {rep['synthetic_random_city_rows']} | Validated city rows: {rep['validated_real_city_rows']} across {rep['real_city_count']} cities")
    print(f"Mumbai demo rows: {rep['mumbai_demo_rows']} | Geo outliers (>25 km): {rep['geo_outlier_rows_gt_25km']}")
    print(f"Anomalies flagged (unchanged): AC >22kW = {rep['ac_above_22kw_rows']} | DC Fast <=22kW = {rep['dc_fast_at_or_below_22kw_rows']}")
