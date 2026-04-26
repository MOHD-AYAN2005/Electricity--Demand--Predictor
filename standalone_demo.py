"""
standalone_demo.py — Run the full pipeline in terminal (no web server).
Perfect for testing the ML logic before launching the web app.

Usage:
    python standalone_demo.py
"""

import numpy as np
import pandas as pd
import os, warnings
warnings.filterwarnings("ignore")

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ── 1. Generate Data ──────────────────────────────────────────────────────────
print("=" * 60)
print(" ELECTRICITY DEMAND PREDICTOR — STANDALONE DEMO")
print("=" * 60)

from generate_data import generate_electricity_data
print("\n[1/4] Generating 2-year synthetic dataset…")
df = generate_electricity_data(days=365*2, output_file="data/electricity_data.csv")
print(f"      Rows: {len(df):,} | Columns: {list(df.columns)}")
print(df.tail(3).to_string(index=False))

# ── 2. Train ARIMA ────────────────────────────────────────────────────────────
from arima_model import train_arima, predict_arima, evaluate_arima
print("\n[2/4] Training ARIMA model (this takes ~30 sec)…")
train_arima(df)

# ── 3. Predict ────────────────────────────────────────────────────────────────
from load_balancer import full_analysis
print("\n[3/4] Generating 24-hour forecast…")
forecast = predict_arima(hours=24)
analysis = full_analysis(forecast, capacity=2400)
s = analysis["summary"]
print(f"\n  Peak demand   : {s['peak_mw']:,.1f} MW at {s['peak_hour']:02d}:00")
print(f"  Average load  : {s['avg_mw']:,.1f} MW")
print(f"  Grid surplus  : {s['surplus_mw']:+,.1f} MW")
print(f"  Utilization   : {s['utilization_pct']}%")
print(f"  Risk level    : {s['risk_level'].upper()}")

# ── 4. Suggestions ────────────────────────────────────────────────────────────
print("\n[4/4] Load balancing suggestions:")
for sug in analysis["suggestions"]:
    print(f"\n  [{sug['priority']}] {sug['title']}")
    print(f"  Category : {sug['category']}")
    print(f"  Detail   : {sug['detail']}")
    print(f"  Savings  : ~{sug['savings_mw']} MW")

# ── Evaluate ──────────────────────────────────────────────────────────────────
from arima_model import evaluate_arima
metrics = evaluate_arima(df)
print("\n  Model Evaluation (last 24h):")
print(f"  MAE  : {metrics['mae']} MW")
print(f"  RMSE : {metrics['rmse']} MW")
print(f"  MAPE : {metrics['mape']}%")
print("\n  Done! Now run:  python run.py  to launch the web dashboard.")
