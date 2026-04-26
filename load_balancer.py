from datetime import datetime


GRID_CAPACITY_MW = 2400   # default — override via API/UI


def classify_hour(demand, capacity):
    ratio = demand / capacity
    if ratio >= 0.92:
        return "critical"
    elif ratio >= 0.78:
        return "high"
    elif ratio >= 0.60:
        return "moderate"
    else:
        return "low"


def find_peak_hours(forecast_24h, capacity=GRID_CAPACITY_MW):
    """Return sorted list of peak-hour dicts."""
    peaks = []
    for h, mw in enumerate(forecast_24h):
        status = classify_hour(mw, capacity)
        peaks.append({
            "hour": h,
            "label": f"{h:02d}:00",
            "demand_mw": round(mw, 1),
            "utilization_pct": round(mw / capacity * 100, 1),
            "status": status
        })
    return sorted(peaks, key=lambda x: -x["demand_mw"])


def load_balancing_suggestions(forecast_24h, capacity=GRID_CAPACITY_MW):
    """Generate actionable suggestions based on forecast."""
    peak_mw = max(forecast_24h)
    peak_h  = forecast_24h.index(peak_mw)
    utilization = peak_mw / capacity * 100
    surplus_mw = capacity - peak_mw
    suggestions = []

    # --- Critical overload ---
    if utilization >= 92:
        suggestions.append({
            "priority": "CRITICAL",
            "category": "Emergency",
            "title": "Activate rotational load shedding",
            "detail": (
                f"Demand ({round(peak_mw)} MW) exceeds 92% of grid capacity. "
                "Initiate 15-min rotational cuts in non-critical residential zones "
                f"between {peak_h-1:02d}:00–{peak_h+2:02d}:00."
            ),
            "savings_mw": round(capacity * 0.08)
        })

    # --- Peak shaving via pricing ---
    if utilization >= 75:
        suggestions.append({
            "priority": "HIGH",
            "category": "Demand Response",
            "title": "Time-of-use pricing surge",
            "detail": (
                f"Apply 2.5× tariff from {max(0,peak_h-2):02d}:00 to {min(23,peak_h+2):02d}:00. "
                "Notify consumers 2 hours in advance via SMS / app alert."
            ),
            "savings_mw": round(peak_mw * 0.12)
        })

    # --- Industrial deferral ---
    suggestions.append({
        "priority": "HIGH" if utilization >= 80 else "MEDIUM",
        "category": "Industrial",
        "title": "Request industrial load deferral",
        "detail": (
            f"Ask factories, cold-storage units, and large HVAC operators to shift "
            f"heavy loads away from {max(0,peak_h-1):02d}:00–{min(23,peak_h+3):02d}:00 peak window."
        ),
        "savings_mw": 200
    })

    # --- Solar optimization ---
    suggestions.append({
        "priority": "MEDIUM",
        "category": "Renewable",
        "title": "Optimize solar feed-in priority",
        "detail": (
            "Direct rooftop solar net-metering to peak feeder lines between "
            "11:00–15:00. Estimated contribution: 180–260 MW on clear summer days."
        ),
        "savings_mw": 220
    })

    # --- AC thermostat nudge ---
    if utilization >= 70:
        suggestions.append({
            "priority": "MEDIUM",
            "category": "Consumer",
            "title": "Smart thermostat nudge campaign",
            "detail": (
                "Push notification to smart AC users: raise set-point by 2°C "
                "(e.g., 22→24°C) during peak hours. Each 1°C saves ~6% AC energy."
            ),
            "savings_mw": round(peak_mw * 0.06)
        })

    # --- Battery dispatch ---
    suggestions.append({
        "priority": "LOW",
        "category": "Storage",
        "title": "Dispatch grid-scale battery reserves",
        "detail": (
            "Pre-charge battery banks during low-demand hours (01:00–05:00), "
            f"then dispatch {round(surplus_mw * 0.3)} MW during peak to buffer the spike."
        ),
        "savings_mw": round(max(0, surplus_mw) * 0.3)
    })

    return suggestions


def full_analysis(forecast_24h, capacity=GRID_CAPACITY_MW):
    peak_mw = max(forecast_24h)
    avg_mw  = sum(forecast_24h) / len(forecast_24h)
    peak_h  = forecast_24h.index(peak_mw)
    util    = peak_mw / capacity * 100
    surplus = capacity - peak_mw
    risk    = "critical" if util >= 92 else "high" if util >= 78 else "moderate" if util >= 60 else "low"

    return {
        "summary": {
            "peak_mw": round(peak_mw, 1),
            "peak_hour": peak_h,
            "avg_mw": round(avg_mw, 1),
            "utilization_pct": round(util, 1),
            "surplus_mw": round(surplus, 1),
            "risk_level": risk,
            "capacity_mw": capacity
        },
        "hourly": [
            {
                "hour": h,
                "label": f"{h:02d}:00",
                "demand_mw": round(mw, 1),
                "status": classify_hour(mw, capacity)
            }
            for h, mw in enumerate(forecast_24h)
        ],
        "peaks": find_peak_hours(forecast_24h, capacity)[:5],
        "suggestions": load_balancing_suggestions(forecast_24h, capacity)
    }
