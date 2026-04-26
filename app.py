import os
import json
import numpy as np
import pandas as pd
from flask import Flask, render_template, jsonify, request
from load_balancer import full_analysis, GRID_CAPACITY_MW

app = Flask(__name__)

DATA_FILE   = "data/electricity_data.csv"
ARIMA_MODEL = "models/arima_model.pkl"
LSTM_MODEL  = "models/lstm_model.keras"
LSTM_SCALER = "models/lstm_scaler.pkl"


def load_df():
    if os.path.exists(DATA_FILE):
        return pd.read_csv(DATA_FILE, parse_dates=["timestamp"])
    return None


# ── Routes ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    """Check which models are trained and data is available."""
    return jsonify({
        "data_ready":  os.path.exists(DATA_FILE),
        "arima_ready": os.path.exists(ARIMA_MODEL),
        "lstm_ready":  os.path.exists(LSTM_MODEL),
    })


@app.route("/api/generate_data", methods=["POST"])
def api_generate_data():
    try:
        from generate_data import generate_electricity_data
        df = generate_electricity_data(days=365*2, output_file=DATA_FILE)
        return jsonify({"success": True, "rows": len(df),
                        "message": f"Generated {len(df):,} hourly records (2 years)"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/train", methods=["POST"])
def api_train():
    model_type = request.json.get("model", "arima")
    df = load_df()
    if df is None:
        return jsonify({"success": False, "error": "Generate data first"}), 400

    try:
        if model_type == "arima":
            from arima_model import train_arima
            train_arima(df, model_path=ARIMA_MODEL)
            return jsonify({"success": True, "message": "ARIMA model trained successfully"})

        elif model_type == "lstm":
            from lstm_model import train_lstm
            epochs = request.json.get("epochs", 10)
            result = train_lstm(df, model_path=LSTM_MODEL,
                                scaler_path=LSTM_SCALER, epochs=epochs)
            if result is None:
                return jsonify({"success": False,
                                "error": "TensorFlow not available. Install it to use LSTM."})
            return jsonify({"success": True, "message": f"LSTM trained for {epochs} epochs"})

        else:
            return jsonify({"success": False, "error": "Unknown model type"}), 400

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    body     = request.json or {}
    model_t  = body.get("model", "arima")
    capacity = float(body.get("capacity_mw", GRID_CAPACITY_MW))

    # Optional weather override for what-if analysis
    temp     = body.get("temperature_c")
    humidity = body.get("humidity_pct")

    df = load_df()
    if df is None:
        return jsonify({"success": False, "error": "No data found. Generate data first."}), 400

    try:
        if model_t == "arima":
            if not os.path.exists(ARIMA_MODEL):
                return jsonify({"success": False, "error": "Train ARIMA model first"}), 400
            from arima_model import predict_arima
            forecast = predict_arima(model_path=ARIMA_MODEL, hours=24)

        elif model_t == "lstm":
            if not os.path.exists(LSTM_MODEL):
                return jsonify({"success": False, "error": "Train LSTM model first"}), 400
            from lstm_model import predict_lstm
            forecast = predict_lstm(df, model_path=LSTM_MODEL, scaler_path=LSTM_SCALER)
            if forecast is None:
                return jsonify({"success": False, "error": "LSTM prediction failed"}), 500

        elif model_t == "simulated":
            # Physics-based simulation — no ML model needed
            forecast = simulate_demand(temp, humidity)

        else:
            return jsonify({"success": False, "error": "Unknown model type"}), 400

        analysis = full_analysis(forecast, capacity=capacity)
        return jsonify({"success": True, "model": model_t, **analysis})

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/historical")
def api_historical():
    """Return last 7 days of actual demand for charting."""
    df = load_df()
    if df is None:
        return jsonify({"success": False, "error": "No data"}), 400

    recent = df.tail(7 * 24)[["timestamp", "demand_mw", "temperature_c", "humidity_pct"]]
    recent = recent.copy()
    recent["timestamp"] = recent["timestamp"].astype(str)
    return jsonify({"success": True, "data": recent.to_dict("records")})


@app.route("/api/evaluate", methods=["POST"])
def api_evaluate():
    model_t = request.json.get("model", "arima")
    df = load_df()
    if df is None:
        return jsonify({"success": False, "error": "No data"}), 400
    try:
        if model_t == "arima":
            from arima_model import evaluate_arima
            metrics = evaluate_arima(df, model_path=ARIMA_MODEL)
        else:
            from lstm_model import evaluate_lstm
            metrics = evaluate_lstm(df, model_path=LSTM_MODEL, scaler_path=LSTM_SCALER)
            if metrics is None:
                return jsonify({"success": False, "error": "LSTM not available"}), 500
        return jsonify({"success": True, **metrics})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ── Helpers ─────────────────────────────────────────────────────────────────

def simulate_demand(temp=None, humidity=None):
    """Pure-physics demand simulation (no ML needed)."""
    temp     = float(temp)     if temp     is not None else 42.0
    humidity = float(humidity) if humidity is not None else 65.0

    hour_weights = [
        0.52, 0.48, 0.45, 0.44, 0.46, 0.54,
        0.63, 0.75, 0.86, 0.92, 0.94, 0.96,
        0.98, 0.99, 1.00, 0.99, 0.97, 0.96,
        0.98, 0.97, 0.94, 0.88, 0.76, 0.62
    ]
    hi = temp + 0.33 * humidity - 8.78
    ac_surge = max(0, (hi - 28) ** 1.7 * 3.2)

    forecast = []
    for h in range(24):
        d = (850 + ac_surge * hour_weights[h])
        d += np.random.normal(0, 15)
        forecast.append(max(300, round(float(d), 1)))
    return forecast


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    print("\n  Electricity Demand Predictor running at http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
