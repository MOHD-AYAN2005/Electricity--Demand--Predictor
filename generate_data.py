import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_electricity_data(days=365*2, output_file="data/electricity_data.csv"):
    """
    Generate realistic synthetic electricity demand data for an Indian city (like Lucknow).
    Covers 2 years of hourly readings.
    """
    np.random.seed(42)
    start_date = datetime(2022, 1, 1)
    hours = days * 24
    timestamps = [start_date + timedelta(hours=i) for i in range(hours)]

    records = []
    for ts in timestamps:
        hour = ts.hour
        month = ts.month
        weekday = ts.weekday()  # 0=Mon, 6=Sun
        is_weekend = weekday >= 5
        is_holiday = (month == 10 and ts.day in [2, 24]) or \
                     (month == 1 and ts.day == 26) or \
                     (month == 8 and ts.day == 15)

        # --- Temperature model (Indian climate, Lucknow-style) ---
        seasonal_temp = 15 + 18 * np.sin((month - 3) * np.pi / 6)
        diurnal_temp  = 5 * np.sin((hour - 6) * np.pi / 12)
        temp = seasonal_temp + diurnal_temp + np.random.normal(0, 1.5)
        temp = np.clip(temp, 5, 48)

        # --- Humidity model ---
        base_hum = 40 + 30 * np.sin((month - 6) * np.pi / 6)
        humidity = base_hum + np.random.normal(0, 5)
        humidity = np.clip(humidity, 15, 95)

        # --- Hourly base profile ---
        hour_weights = [
            0.52, 0.48, 0.45, 0.44, 0.46, 0.54,
            0.63, 0.75, 0.86, 0.92, 0.94, 0.96,
            0.98, 0.99, 1.00, 0.99, 0.97, 0.96,
            0.98, 0.97, 0.94, 0.88, 0.76, 0.62
        ]
        h_factor = hour_weights[hour]

        # --- AC surge factor (heat index) ---
        hi = temp + 0.33 * humidity - 8.78
        ac_surge = max(0, (hi - 28) ** 1.7 * 3.2)

        # --- Day type adjustment ---
        day_mult = 0.78 if is_holiday else (0.85 if is_weekend else 1.0)

        # --- Base demand ---
        base_mw = 850
        demand = (base_mw + ac_surge * h_factor) * day_mult
        demand += np.random.normal(0, 25)
        demand = max(300, demand)

        records.append({
            "timestamp": ts,
            "demand_mw": round(demand, 2),
            "temperature_c": round(temp, 2),
            "humidity_pct": round(humidity, 2),
            "hour": hour,
            "day_of_week": weekday,
            "month": month,
            "is_weekend": int(is_weekend),
            "is_holiday": int(is_holiday),
            "heat_index": round(hi, 2)
        })

    df = pd.DataFrame(records)
    df.to_csv(output_file, index=False)
    print(f"Generated {len(df)} hourly records -> {output_file}")
    return df

if __name__ == "__main__":
    generate_electricity_data()
