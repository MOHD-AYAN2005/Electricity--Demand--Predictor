#!/usr/bin/env python3
"""
Quick-start script for Electricity Demand Predictor.
Installs lightweight dependencies and launches the app.

Usage:
    python run.py            # just run the app (if deps installed)
    python run.py --install  # install deps first, then run
    python run.py --demo     # generate data + train ARIMA + run
"""

import subprocess
import sys
import os
import argparse

CORE_DEPS = [
    "flask",
    "pandas",
    "numpy",
    "scikit-learn",
    "statsmodels",
    "plotly",
    "joblib",
]

OPTIONAL_DEPS = ["tensorflow"]  # heavy; optional for LSTM


def pip(packages):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet"] + packages)


def run_app():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    print("\n  Starting GridIQ — Electricity Demand Predictor")
    print("  Open your browser at: http://127.0.0.1:5000\n")
    os.system(f"{sys.executable} app.py")


def demo_mode():
    """Generate data and train ARIMA automatically, then run."""
    import generate_data
    import arima_model

    print("\n[DEMO] Generating 2-year synthetic dataset…")
    df = generate_data.generate_electricity_data(days=365*2, output_file="data/electricity_data.csv")

    print("\n[DEMO] Training ARIMA model…")
    arima_model.train_arima(df)

    print("\n[DEMO] Setup complete! Launching web app…")
    run_app()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--install", action="store_true", help="Install dependencies first")
    parser.add_argument("--demo",    action="store_true", help="Auto-setup and run")
    parser.add_argument("--lstm",    action="store_true", help="Also install TensorFlow for LSTM")
    args = parser.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    if args.install or args.lstm:
        print("Installing core dependencies…")
        pip(CORE_DEPS)
        if args.lstm:
            print("Installing TensorFlow (this may take a while)…")
            pip(OPTIONAL_DEPS)
        print("Installation complete!\n")

    if args.demo:
        demo_mode()
    else:
        run_app()
