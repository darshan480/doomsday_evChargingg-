"""Risk agent assigning Low / Medium / High reliability risk badges."""

import pandas as pd

import config
from src.data.eda import assign_risk_badge, compute_reliability_score
from src.sim.simulator import get_city_stations


def assess_stations_risk(stations_df: pd.DataFrame) -> pd.DataFrame:
    """Ensure reliability_score (0-100) and risk_badge (Low/Medium/High) are populated."""
    df = stations_df.copy()
    if "reliability_score" not in df.columns:
        df["reliability_score"] = compute_reliability_score(df)
    if "risk_badge" not in df.columns:
        df["risk_badge"] = assign_risk_badge(df["reliability_score"])
    return df


def summarize_city_risk(city: str, top_n: int = 5) -> dict:
    """Summarize station reliability scores and risk badges for a city."""
    df = assess_stations_risk(get_city_stations(city))
    counts = df["risk_badge"].value_counts().to_dict()
    cols = [
        "Station ID",
        "Address",
        "Installation Year",
        "Maintenance Frequency",
        "Reviews (Rating)",
        "reliability_score",
        "risk_badge",
    ]
    safest = df.sort_values("reliability_score", ascending=False)[cols].head(top_n)
    riskiest = df.sort_values("reliability_score", ascending=True)[cols].head(top_n)
    return {
        "city": city,
        "total_stations": int(len(df)),
        "mean_reliability_score": round(float(df["reliability_score"].mean()), 1),
        "risk_counts": {
            "Low": int(counts.get("Low", 0)),
            "Medium": int(counts.get("Medium", 0)),
            "High": int(counts.get("High", 0)),
        },
        "safest_stations": safest.to_dict(orient="records"),
        "riskiest_stations": riskiest.to_dict(orient="records"),
        "note": "Reliability 0-100 uses heuristic weights: 40 age + 40 maintenance + 20 rating.",
    }
