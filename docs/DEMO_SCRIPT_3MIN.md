# 3-Minute Live Demo Script — BEDROCK (TRIGON 2.0)

**Setup before going on stage:**
1. Open terminal in `d:\EV` and start Streamlit: `.\.venv\Scripts\python.exe -m streamlit run app.py`
2. Open browser to `http://localhost:8501`. Keep `About the Data` pre-viewed or start on `Find a Charger`.

---

### [0:00 – 0:30] Hook & Data Integrity (`About the Data` tab)
- **Say:** *"Hi judges! When a blackout or evacuation hits a city, EV drivers rush to the nearest charger, creating gridlock at a few stations while other chargers sit empty. We built **BEDROCK**—an EV Charging Demand, Disaster Routing, and Infrastructure Planning agent."*
- **Click:** Open **About the Data** in the sidebar.
- **Point out:** *"First, we audited the 5,000-row dataset honestly: we caught and excluded 500 synthetic 'Random Rd' rows, flagged 2,595 AC stations listed above 22 kW without altering raw values, and proved daily Usage Stats is uniform random noise (5-fold RF R² = -0.016), so we didn't fake a usage model. Everything dynamic—waits, demand, failures—is transparently labeled **SIMULATED**."*

### [0:30 – 1:15] Driver Experience (`Find a Charger` tab)
- **Click:** Switch to **Find a Charger**. Select **Mumbai**, **Battery 12%**, **Connector CCS**, **Mode Fastest**.
- **Click on the Folium map** near central Mumbai to move the driver's location.
- **Say:** *"A stranded driver clicks the map and immediately gets their top 3 reachable stations with a full breakdown: drive time, SIMULATED wait predicted by our Random Forest (9.23 min MAE on held-out Mumbai/Berlin/Toronto), charging time, estimated cost, and reliability risk badge. They can switch to **Cheapest**, **Greenest**, or **Most Reliable** in one click—and we explicitly note map lines are straight lines, not road routes."*

### [1:15 – 2:05] Doomsday Rerouting (`Emergency & Rerouting` tab)
- **Click:** Switch to **Emergency & Rerouting**. Select **Mumbai**, scenario **`blackout`** (or **`combined`**).
- **Point out the side-by-side metrics:** *"Under a simulated blackout, the naive `Nearest` baseline strands **34.6%** of drivers. Our **BEDROCK** policy—using SciPy `linear_sum_assignment` in low-battery-first priority waves—drops stranding to **0.2%**, rescuing **~928 drivers** on the exact same failed stations."*
- **Live interaction:** Add one station in *"Report additional broken station(s)"* (e.g., `EVS00620`) and show the red failure dots + BEDROCK rerouting immediately.

### [2:05 – 2:35] Bilingual Chatbot + Agent Trace (`Chat Assistant` tab)
- **Click:** Switch to **Chat Assistant**.
- **Click quick example:** `"Where can I charge fastest in Mumbai with 12% battery and CCS?"`
- **Point out the Agent Trace Panel:** *"Our orchestrator uses Gemini function calling—or our offline keyword/regex fallback if quota or Wi-Fi drops—and never invents numbers. The Agent Trace shows which agent ran, exact extracted inputs, and why."*
- **Switch toggle to Hindi** and click the Hindi example (`"मुंबई में 15% बैटरी पर सबसे सस्ता चार्जर कहाँ मिलेगा?"`) to show instant bilingual support.

### [2:35 – 3:00] Planner & Close (`Infrastructure Planner` tab)
- **Click:** Switch to **Infrastructure Planner** (**Mumbai**, **`combined`**, **k=5**).
- **Say:** *"Finally, for city planners: we compute each station's **Doom Score**—removing `EVS00620` alone strands +23 extra drivers—then use **KMeans** on unserved drivers to place 5 new 8-spot stations and re-simulate the exact same disaster. Measured impact: BEDROCK stranding drops from **18.5% to 16.2%**, serving **90 additional drivers** (100% of the new slots). Thank you!"*
