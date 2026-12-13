"""Phase 7: Chatbot Orchestrator with Gemini function calling + offline keyword/regex fallback.

Gemini never invents stations or numbers; it only selects tool functions and explains
grounded tool outputs. When GEMINI_API_KEY is missing or an API/network error occurs,
the deterministic keyword/regex fallback handles English and Hindi queries seamlessly.
"""

import re
from typing import Any

import config
from src.agents.emergency_agent import run_emergency_comparison
from src.agents.risk_agent import summarize_city_risk
from src.agents.route_agent import recommend_top_stations
from src.agents.wait_predictor import summarize_city_waits
from src.sim.simulator import VALID_SCENARIOS, _load_all_city_stations


CITY_ALIASES = {
    "sao paulo": "São Paulo",
    "são paulo": "São Paulo",
    "la": "Los Angeles",
    "l.a.": "Los Angeles",
    "sf": "San Francisco",
    "mumbai": "Mumbai",
    "मुंबई": "Mumbai",
    "बंबई": "Mumbai",
    "delhi": "Mumbai",  # fallback note if asked? No, only map real cities!
    "berlin": "Berlin",
    "बर्लिन": "Berlin",
    "toronto": "Toronto",
    "टोरंटो": "Toronto",
    "dubai": "Dubai",
    "दुबई": "Dubai",
    "bangkok": "Bangkok",
    "बैंकॉक": "Bangkok",
    "beijing": "Beijing",
    "बीजिंग": "Beijing",
    "cape town": "Cape Town",
    "chicago": "Chicago",
    "los angeles": "Los Angeles",
    "mexico city": "Mexico City",
    "moscow": "Moscow",
    "san francisco": "San Francisco",
    "seoul": "Seoul",
    "sydney": "Sydney",
    "सिडनी": "Sydney",
}
# Remove non-dataset alias if accidentally mapped
CITY_ALIASES.pop("delhi", None)


def _valid_cities() -> list[str]:
    return sorted(_load_all_city_stations()["city"].unique().tolist())


def _extract_city(text: str, default_city: str = "Mumbai") -> str:
    low = text.lower()
    for city in _valid_cities():
        if city.lower() in low:
            return city
    for alias, canonical in CITY_ALIASES.items():
        if alias in low or alias in text:
            return canonical
    return default_city


def _extract_battery(text: str, default_battery: float = 15.0) -> float:
    m = re.search(r"(\d{1,3})\s*(?:%|percent|pct|battery|बैटरी|प्रतिशत)", text, flags=re.IGNORECASE)
    if m:
        val = float(m.group(1))
        return max(3.0, min(100.0, val))
    return default_battery


def _extract_connector(text: str) -> str:
    low = text.lower()
    if "ccs" in low or "सीसीएस" in text:
        return "CCS"
    if "chademo" in low or "चाडेमो" in text:
        return "CHAdeMO"
    if "type 2" in low or "type2" in low or "टाइप 2" in text:
        return "Type 2"
    if "tesla" in low or "टेस्ला" in text:
        return "Tesla"
    return "Any"


def _extract_mode(text: str) -> str:
    low = text.lower()
    if any(k in low or k in text for k in ("cheap", "cost", "price", "sasta", "सस्ता", "कम खर्च")):
        return "Cheapest"
    if any(k in low or k in text for k in ("green", "solar", "renewable", "eco", "हरित", "सौर")):
        return "Greenest"
    if any(k in low or k in text for k in ("reliable", "safe", "trust", "भरोसेमंद", "सुरक्षित")):
        return "Most Reliable"
    return "Fastest"


def _extract_hour(text: str, default_hour: int = config.RUSH_START_HOUR) -> int:
    m = re.search(r"(?:at|hour|@|बजे)\s*(\d{1,2})\b", text, flags=re.IGNORECASE)
    if m:
        h = int(m.group(1))
        if 0 <= h <= 23:
            return h
    return default_hour


def _extract_scenario(text: str) -> str:
    low = text.lower()
    if "combined" in low or "संयुक्त" in text:
        return "combined"
    if any(k in low or k in text for k in ("evac", "escape", "निकासी")):
        return "evacuation"
    if any(k in low or k in text for k in ("random", "failure", "breakdown", "खराबी")):
        return "random_failure"
    if any(k in low or k in text for k in ("blackout", "power", "outage", "ब्लैकआउट", "बिजली")):
        return "blackout"
    return "blackout"


def _detect_language(text: str, requested_language: str) -> str:
    if requested_language == "Hindi":
        return "Hindi"
    if re.search(r"[\u0900-\u097F]", text):
        return "Hindi"
    hindi_roman = ("kahan", "chahiye", "sasta", "bijli", "madad", "kaise", "kitna", "batao")
    if any(w in text.lower().split() for w in hindi_roman):
        return "Hindi"
    return requested_language


def _format_fallback_reply(agent_name: str, tool_out: dict, language: str) -> str:
    """Format grounded tool outputs into English or Hindi without inventing any data."""
    is_hi = language == "Hindi"

    if agent_name == "Route Agent":
        recs = tool_out.get("recommendations", [])
        if not recs:
            if is_hi:
                return (
                    f"**{tool_out['city']}** में आपकी **{tool_out['battery_pct']:.0f}%** बैटरी "
                    f"(रेंज ~**{tool_out['range_km']} km**) के भीतर कोई उपयुक्त खुला चार्जर नहीं मिला।"
                )
            return (
                f"No working, open station with connector **{tool_out['connector']}** was found in "
                f"**{tool_out['city']}** within your **{tool_out['range_km']} km** range ({tool_out['battery_pct']:.0f}% battery)."
            )
        lines = []
        if is_hi:
            lines.append(
                f"**{tool_out['city']}** में **{tool_out['mode']}** मोड के लिए शीर्ष {len(recs)} चार्जर "
                f"(बैटरी {tool_out['battery_pct']:.0f}%, अनुमानित प्रतीक्षा SIMULATED है):"
            )
            for i, r in enumerate(recs, 1):
                lines.append(
                    f"{i}. **{r['Station ID']}** ({r['road_km']} km) — कुल **{r['total_min']} मिनट** "
                    f"(ड्राइव {r['drive_min']}m + SIMULATED प्रतीक्षा {r['predicted_wait_min']}m + चार्ज {r['charge_min']}m), "
                    f"लागत **${r['estimated_cost_usd']:.2f}**, विश्वसनीयता **{r['reliability_score']:.0f}/100 ({r['risk_badge']})**।"
                )
        else:
            lines.append(
                f"Top {len(recs)} stations in **{tool_out['city']}** for **{tool_out['mode']}** mode "
                f"(battery {tool_out['battery_pct']:.0f}%, range {tool_out['range_km']} km; wait times are **SIMULATED**):"
            )
            for i, r in enumerate(recs, 1):
                lines.append(
                    f"{i}. **{r['Station ID']}** — **{r['total_min']} min** total "
                    f"({r['drive_min']}m drive + {r['predicted_wait_min']}m SIMULATED wait + {r['charge_min']}m charge), "
                    f"**${r['estimated_cost_usd']:.2f}**, reliability **{r['reliability_score']:.0f}/100 ({r['risk_badge']} risk)**. "
                    f"*Reason:* {r['reason']}"
                )
        return "\n".join(lines)

    if agent_name == "Emergency Agent":
        n_res = tool_out["nearest"]
        b_res = tool_out["bedrock"]
        if is_hi:
            return (
                f"**{tool_out['city']}** में **{tool_out['scenario']}** आपदा सिमुलेशन (**SIMULATED**):\n"
                f"- विफल स्टेशन: **{n_res['n_failed']}** | कुल ड्राइवर: **{n_res['n_drivers']}**\n"
                f"- Nearest (बेसलाइन): **{n_res['stranded_pct']:.1f}%** फंसे, औसत प्रतीक्षा **{n_res['avg_wait_min']:.1f} मिनट**\n"
                f"- BEDROCK (हमारा एजेंट): **{b_res['stranded_pct']:.1f}%** फंसे, औसत प्रतीक्षा **{b_res['avg_wait_min']:.1f} मिनट**\n"
                f"- BEDROCK ने **{tool_out['drivers_rescued_estimate']}** अतिरिक्त ड्राइवरों को बचाया (**{tool_out['stranded_reduction_pp']:+.1f} pp** सुधार)।"
            )
        return (
            f"**{tool_out['city']}** `{tool_out['scenario']}` disaster simulation (**SIMULATED**):\n"
            f"- Failed stations: **{n_res['n_failed']}** | Simulated drivers: **{n_res['n_drivers']}**\n"
            f"- **Nearest (Baseline):** {n_res['stranded_pct']:.1f}% stranded, {n_res['avg_wait_min']:.1f}m avg wait\n"
            f"- **BEDROCK (Capacity-Aware):** {b_res['stranded_pct']:.1f}% stranded, {b_res['avg_wait_min']:.1f}m avg wait\n"
            f"- **Impact:** {tool_out['stranded_reduction_pp']:.1f} pp reduction (~**{tool_out['drivers_rescued_estimate']}** drivers rescued)."
        )

    if agent_name == "Wait Predictor":
        if is_hi:
            return (
                f"**{tool_out['city']}** में {tool_out['working_open_stations']} खुले स्टेशनों की **SIMULATED** औसत प्रतीक्षा "
                f"**{tool_out['mean_wait_min']} मिनट** (P95: {tool_out.get('p95_wait_min', 0)} मिनट) है।"
            )
        top_low = ", ".join(f"{s['Station ID']} ({s['predicted_wait_min']}m)" for s in tool_out.get("low_wait_stations", [])[:3])
        return (
            f"**{tool_out['city']}** wait forecast (**SIMULATED**, {tool_out['working_open_stations']} open stations): "
            f"mean **{tool_out['mean_wait_min']} min** (P95 **{tool_out.get('p95_wait_min', 0)} min**). "
            f"Lowest predicted waits: {top_low}."
        )

    if agent_name == "Risk Agent":
        rc = tool_out["risk_counts"]
        top_risky = ", ".join(
            f"{s['Station ID']} ({s['reliability_score']:.0f}/100)" for s in tool_out.get("riskiest_stations", [])[:3]
        )
        if is_hi:
            return (
                f"**{tool_out['city']}** जोखिम सारांश ({tool_out['total_stations']} स्टेशन, औसत स्कोर {tool_out['mean_reliability_score']}/100): "
                f"Low={rc['Low']}, Medium={rc['Medium']}, High={rc['High']}। सबसे अधिक जोखिम वाले: {top_risky}।"
            )
        return (
            f"**{tool_out['city']}** risk summary ({tool_out['total_stations']} stations, mean reliability **{tool_out['mean_reliability_score']}/100**): "
            f"Low risk: **{rc['Low']}**, Medium: **{rc['Medium']}**, High: **{rc['High']}**. "
            f"Highest-risk stations: {top_risky}."
        )

    if agent_name == "Planner Agent":
        if tool_out.get("status") == "unavailable":
            return tool_out.get("message", "Planner module is not available yet.")
        top_doom = tool_out.get("top_critical_stations", [])
        sites = tool_out.get("suggested_sites", [])
        imp = tool_out.get("improvement", {})
        if is_hi:
            return (
                f"**{tool_out['city']}** प्लानर विश्लेषण (**SIMULATED**): "
                f"सबसे महत्वपूर्ण स्टेशन `{top_doom[0]['station_id'] if top_doom else 'N/A'}` है। "
                f"{len(sites)} नए स्टेशन जोड़ने से फंसे ड्राइवर **{imp.get('before_stranded_pct', 0):.1f}%** से घटकर "
                f"**{imp.get('after_stranded_pct', 0):.1f}%** हो गए।"
            )
        crit_txt = (
            f"`{top_doom[0]['station_id']}` (doom score +{top_doom[0]['extra_stranded_drivers']} extra stranded)"
            if top_doom
            else "N/A"
        )
        return (
            f"**{tool_out['city']}** infrastructure planner (**SIMULATED**, `{tool_out.get('scenario', 'blackout')}`):\n"
            f"- Most critical station to protect: {crit_txt}\n"
            f"- Suggested **{len(sites)}** new KMeans site(s) where stranded drivers cluster\n"
            f"- Measured re-simulation impact: stranded drops from **{imp.get('before_stranded_pct', 0):.1f}%** "
            f"to **{imp.get('after_stranded_pct', 0):.1f}%** ({imp.get('stranded_delta_pp', 0):+.1f} pp)."
        )

    return str(tool_out)


def _fallback_orchestrate(query: str, language: str, default_city: str, fallback_reason: str) -> dict:
    """Deterministic keyword/regex router + grounded formatter (zero internet/quota needed)."""
    city = _extract_city(query, default_city=default_city)
    low = query.lower()
    trace: list[dict[str, Any]] = []

    if any(k in low or k in query for k in ("plan", "build", "add station", "where to add", "doom", "expansion", "नया स्टेशन", "कहाँ लगाएं")):
        scenario = _extract_scenario(query)
        m_k = re.search(r"(\d+)\s*(?:new|station|site|स्टेशन)", low)
        k_new = max(1, min(10, int(m_k.group(1)))) if m_k else 3
        inputs = {"city": city, "k_new": k_new, "scenario": scenario}
        why = "Keyword/regex fallback matched infrastructure planning / doom score / new station keywords."
        try:
            from src.agents.planner_agent import run_planner_analysis
            out = run_planner_analysis(city=city, k_new=k_new, scenario=scenario, seed=0)
        except Exception as exc:
            out = {"status": "unavailable", "message": f"Planner agent unavailable: {exc}"}
        agent_name = "Planner Agent"

    elif any(k in low or k in query for k in ("disaster", "emergency", "blackout", "evac", "combined", "outage", "broken", "reroute", "fail", "आपातकाल", "ब्लैकआउट", "बिजली")):
        scenario = _extract_scenario(query)
        inputs = {"city": city, "scenario": scenario, "seed": 0}
        why = "Keyword/regex fallback matched disaster / blackout / evacuation / reroute keywords."
        out = run_emergency_comparison(city=city, scenario=scenario, seed=0, return_details=False)
        agent_name = "Emergency Agent"

    elif any(k in low or k in query for k in ("wait", "queue", "crowd", "busy", "इंतजार", "भीड़")):
        hour = _extract_hour(query)
        inputs = {"city": city, "hour": hour, "scenario": "normal"}
        why = "Keyword/regex fallback matched wait-time / queue prediction keywords."
        out = summarize_city_waits(city=city, hour=hour)
        agent_name = "Wait Predictor"

    elif any(k in low or k in query for k in ("risk", "reliable", "reliability", "badge", "maintenance", "जोखिम", "भरोसेमंद")):
        inputs = {"city": city}
        why = "Keyword/regex fallback matched station risk / reliability keywords."
        out = summarize_city_risk(city=city)
        agent_name = "Risk Agent"

    else:
        battery = _extract_battery(query)
        connector = _extract_connector(query)
        mode = _extract_mode(query)
        hour = _extract_hour(query)
        inputs = {
            "city": city,
            "battery_pct": battery,
            "connector": connector,
            "mode": mode,
            "hour": hour,
        }
        why = "Keyword/regex fallback routed driver charger lookup to Route Agent."
        out = recommend_top_stations(
            city=city, battery_pct=battery, connector=connector, mode=mode, hour=hour
        )
        agent_name = "Route Agent"

    trace.append(
        {
            "step": "fallback_routing",
            "agent": agent_name,
            "inputs": inputs,
            "why": why,
            "output_keys": list(out.keys()),
        }
    )

    reply = _format_fallback_reply(agent_name, out, language)
    return {
        "reply": reply,
        "language": language,
        "engine": "fallback",
        "fallback_reason": fallback_reason,
        "trace": trace,
        "tool_result": out,
    }


def _has_usable_gemini_key() -> bool:
    key = config.GEMINI_API_KEY
    return bool(key) and key != "your_gemini_api_key_here" and len(key) > 15


def orchestrate_query(
    query: str,
    language: str = "English",
    default_city: str = "Mumbai",
) -> dict:
    """Route a user question via Gemini function calling or offline keyword/regex fallback."""
    detected_lang = _detect_language(query, language)

    if not _has_usable_gemini_key():
        return _fallback_orchestrate(
            query=query,
            language=detected_lang,
            default_city=default_city,
            fallback_reason="No valid GEMINI_API_KEY in .env; running offline keyword/regex fallback.",
        )

    trace: list[dict[str, Any]] = []
    captured_results: list[dict[str, Any]] = []

    # Define grounded tool wrappers that Gemini can call
    def route_charger_tool(
        city: str = default_city,
        battery_pct: float = 15.0,
        connector: str = "Any",
        mode: str = "Fastest",
        hour: int = config.RUSH_START_HOUR,
    ) -> dict:
        """Find top 3 reachable EV charging stations in a city for a driver."""
        inputs = {
            "city": city,
            "battery_pct": battery_pct,
            "connector": connector,
            "mode": mode,
            "hour": hour,
        }
        res = recommend_top_stations(**inputs)
        trace.append(
            {
                "step": "gemini_tool_call",
                "agent": "Route Agent",
                "inputs": inputs,
                "why": "Selected by Gemini function calling for driver charging recommendation.",
                "output_keys": list(res.keys()),
            }
        )
        captured_results.append(res)
        return res

    def emergency_simulation_tool(
        city: str = default_city,
        scenario: str = "blackout",
        seed: int = 0,
    ) -> dict:
        """Simulate a disaster scenario (normal, blackout, random_failure, evacuation, combined) and compare nearest vs BEDROCK."""
        inputs = {"city": city, "scenario": scenario, "seed": seed}
        res = run_emergency_comparison(**inputs, return_details=False)
        trace.append(
            {
                "step": "gemini_tool_call",
                "agent": "Emergency Agent",
                "inputs": inputs,
                "why": "Selected by Gemini function calling for disaster simulation and rerouting.",
                "output_keys": list(res.keys()),
            }
        )
        captured_results.append(res)
        return res

    def wait_predictor_tool(city: str = default_city, hour: int = config.RUSH_START_HOUR) -> dict:
        """Predict SIMULATED station wait times in a city using the trained Random Forest."""
        inputs = {"city": city, "hour": hour}
        res = summarize_city_waits(**inputs)
        trace.append(
            {
                "step": "gemini_tool_call",
                "agent": "Wait Predictor",
                "inputs": inputs,
                "why": "Selected by Gemini function calling for city wait-time summary.",
                "output_keys": list(res.keys()),
            }
        )
        captured_results.append(res)
        return res

    def risk_agent_tool(city: str = default_city) -> dict:
        """Summarize station reliability scores (0-100) and Low/Medium/High risk badges in a city."""
        inputs = {"city": city}
        res = summarize_city_risk(**inputs)
        trace.append(
            {
                "step": "gemini_tool_call",
                "agent": "Risk Agent",
                "inputs": inputs,
                "why": "Selected by Gemini function calling for station reliability and risk badges.",
                "output_keys": list(res.keys()),
            }
        )
        captured_results.append(res)
        return res

    def planner_agent_tool(
        city: str = default_city,
        k_new: int = 3,
        scenario: str = "blackout",
    ) -> dict:
        """Find critical stations (doom score) and suggest k_new optimal sites via KMeans + re-simulation."""
        inputs = {"city": city, "k_new": k_new, "scenario": scenario}
        try:
            from src.agents.planner_agent import run_planner_analysis
            res = run_planner_analysis(city=city, k_new=k_new, scenario=scenario, seed=0)
        except Exception as exc:
            res = {"status": "unavailable", "message": f"Planner agent unavailable: {exc}"}
        trace.append(
            {
                "step": "gemini_tool_call",
                "agent": "Planner Agent",
                "inputs": inputs,
                "why": "Selected by Gemini function calling for infrastructure planning.",
                "output_keys": list(res.keys()),
            }
        )
        captured_results.append(res)
        return res

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=config.GEMINI_API_KEY)
        valid_cities_str = ", ".join(_valid_cities())
        sys_prompt = (
            f"You are BEDROCK, an EV Charging Demand & Disaster Routing Assistant. "
            f"Available cities: {valid_cities_str}. Available scenarios: {', '.join(VALID_SCENARIOS)}. "
            f"ALWAYS call one of the provided tool functions to answer questions. "
            f"NEVER invent station IDs, distances, wait times, or percentages—explain ONLY the numbers returned by the tool. "
            f"Always label wait times, disaster counts, and stranding stats as SIMULATED. "
            f"Respond in {detected_lang}."
        )
        resp = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=query,
            config=types.GenerateContentConfig(
                system_instruction=sys_prompt,
                tools=[
                    route_charger_tool,
                    emergency_simulation_tool,
                    wait_predictor_tool,
                    risk_agent_tool,
                    planner_agent_tool,
                ],
                temperature=0.2,
            ),
        )
        reply_text = (resp.text or "").strip()
        if not trace:
            # Ensure a tool always runs even if Gemini answered without calling one
            return _fallback_orchestrate(
                query=query,
                language=detected_lang,
                default_city=default_city,
                fallback_reason="Gemini replied without calling a tool; enforced grounded fallback tool call.",
            )
        return {
            "reply": reply_text,
            "language": detected_lang,
            "engine": "gemini",
            "fallback_reason": None,
            "trace": trace,
            "tool_result": captured_results[-1] if captured_results else {},
        }
    except Exception as exc:
        # Never expose raw API keys in error messages; fall back cleanly
        return _fallback_orchestrate(
            query=query,
            language=detected_lang,
            default_city=default_city,
            fallback_reason=f"Gemini unavailable ({type(exc).__name__}); using offline keyword/regex fallback.",
        )


if __name__ == "__main__":
    samples = [
        ("English", "Where can I charge fastest in Mumbai with 12% battery and CCS?"),
        ("English", "What happens in a blackout in Berlin and how does BEDROCK reroute?"),
        ("English", "Which stations in Toronto have high risk?"),
        ("Hindi", "मुंबई में 15% बैटरी पर सबसे सस्ता चार्जर कहाँ मिलेगा?"),
    ]
    print("=== PHASE 7 CHATBOT ORCHESTRATOR TEST ===")
    for lang, q in samples:
        out = orchestrate_query(q, language=lang)
        print(f"\nQ ({lang}): {q}")
        print(f"Engine: {out['engine']} | Trace: {out['trace'][0]['agent']} {out['trace'][0]['inputs']}")
        print(f"Reply:\n{out['reply']}")
