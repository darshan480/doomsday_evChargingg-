# Hackathon Judge Q&A — BEDROCK

1. **Q: Your dataset has no wait times, timestamps, or outages. Aren't your wait-time and disaster numbers made up?**
   **A:** They are **SIMULATED** from transparent domain assumptions centralized in `config.py`, and we label every simulated metric as `SIMULATED` in both the UI and code. When real-world datasets lack queue logs, building an explicit, auditable simulation—and validating that our ML model generalizes to unseen cities (`Mumbai`, `Berlin`, `Toronto`)—is the scientifically honest approach.

2. **Q: Why does your Random Forest predict `nearest` waits instead of `bedrock` waits?**
   **A:** During normal operation without central coordination, drivers pick the nearest charger. Predicting those uncoordinated waits lets the Route Agent warn a driver when a nearby fast charger is likely to be congested, while BEDROCK's city-wide dispatcher directly coordinates slots across all drivers.

3. **Q: How good is your ML Wait Predictor, and how did you prevent data leakage?**
   **A:** We held out three entire cities (**Mumbai, Berlin, Toronto** — 11,723 test rows) while training on 12 other cities (48,974 rows), and used *only* features knowable without running the simulation (spots, slots, kW, distance to centre, distance to nearest working neighbor, working stations/spots within 2 km, city demand, city spots). On the 3 unseen cities, MAE is **9.23 min** vs **15.74 min** for guessing the training mean (**R² = 0.4927**).

4. **Q: Why did you exclude 500 rows and flag 2,595 AC rows instead of fixing them?**
   **A:** The 500 `"Random Rd, City N"` rows have synthetic coordinates scattered across random latitudes/longitudes, which would distort real-city centers and distances. Conversely, the 2,595 AC rows with >22 kW sit inside real cities with valid coordinates and spots, so we preserve the original data and attach an `ac_high_kw_flag` warning in the UI.

5. **Q: Why didn't you build a model to predict `Usage Stats (avg users/day)`?**
   **A:** We tested a 5-fold Random Forest regressor predicting `Usage Stats` from all other columns and got R² scores from `-0.0419` to `+0.001` (mean **-0.0162**). `Usage Stats` is nearly uniform random noise (10–100), so predicting it would be overfitting noise.

6. **Q: How does BEDROCK outperform `nearest` by 30–45 percentage points?**
   **A:** `nearest` sends drivers to the closest charger regardless of queue depth, overflowing small 2-spot stations while nearby 8-spot stations sit underused. BEDROCK runs `scipy.optimize.linear_sum_assignment` across valid slots (`wait ≤ 60 min`) in low-battery-first priority waves, minimizing `travel_time + wait` while prioritizing low-battery drivers who have fewer stations in range.

7. **Q: Why does BEDROCK's average wait sometimes look slightly higher in `evacuation` (`18.3m` vs `12.1m`)?**
   **A:** Selection bias in `nearest`: `nearest` strands 49.3% of drivers (excluding their >60 min waits from served avg wait). BEDROCK rescues an extra 45.4% of drivers by routing them to secondary chargers with 15–45 min waits instead of leaving them stranded.

8. **Q: What happens if Gemini API fails, hits quota, or has no internet at the venue?**
   **A:** `src/agents/orchestrator.py` automatically falls back to a deterministic keyword/regex router supporting both English and Hindi, calling the exact same grounded Python agents and displaying the fallback reason in the Agent Trace panel.

9. **Q: How do you measure Planner improvement fairly?**
   **A:** `run_scenario` generates disaster failures and drivers strictly from the base city stations first using the seed, then appends the `k` KMeans-suggested stations (`Usage Stats = 0`, hardened working status) afterward—guaranteeing before/after runs face the exact same disaster and driver wave.

10. **Q: What would it take to deploy this with real city data?**
    **A:** Swap two adapters without changing any agent interface: (1) live charger availability/telemetry via OCPP or OCPI feeds into `is_open_at_hour` / `forced_failed_ids`, and (2) an OSRM/Mapbox matrix API replacing `straight_line × 1.3` in `src/geo.py`.
