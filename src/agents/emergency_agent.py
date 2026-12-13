"""Emergency agent: runs disaster scenarios and compares nearest vs BEDROCK rerouting."""

from src.sim.simulator import VALID_SCENARIOS, run_scenario


def run_emergency_comparison(
    city: str,
    scenario: str = "blackout",
    seed: int = 0,
    broken_station_ids: list[str] | None = None,
    arrival_share: float | None = None,
    return_details: bool = True,
) -> dict:
    """Run nearest vs BEDROCK side by side on identical seed-deterministic failures (SIMULATED)."""
    if scenario not in VALID_SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Valid: {VALID_SCENARIOS}")

    params = {}
    if broken_station_ids:
        params["forced_failed_ids"] = list(broken_station_ids)
    if arrival_share is not None:
        params["arrival_share"] = float(arrival_share)

    nearest_res = run_scenario(
        city=city,
        scenario=scenario,
        policy="nearest",
        seed=seed,
        params=params or None,
        return_details=return_details,
    )
    bedrock_res = run_scenario(
        city=city,
        scenario=scenario,
        policy="bedrock",
        seed=seed,
        params=params or None,
        return_details=return_details,
    )

    n_drivers = nearest_res["n_drivers"]
    nearest_stranded_cnt = round(nearest_res["stranded_pct"] / 100.0 * n_drivers)
    bedrock_stranded_cnt = round(bedrock_res["stranded_pct"] / 100.0 * n_drivers)
    drivers_rescued = max(0, nearest_stranded_cnt - bedrock_stranded_cnt)

    return {
        "city": city,
        "scenario": scenario,
        "seed": int(seed),
        "broken_station_ids": list(broken_station_ids or []),
        "nearest": nearest_res,
        "bedrock": bedrock_res,
        "stranded_reduction_pp": round(nearest_res["stranded_pct"] - bedrock_res["stranded_pct"], 2),
        "drivers_rescued_estimate": int(drivers_rescued),
        "is_simulated": True,
    }
