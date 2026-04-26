# ⚡ GridIQ — Electricity Demand Predictor (Summer Load)

Predict electricity demand spikes caused by summer AC usage, identify peak hours,
and get intelligent load balancing suggestions. Includes ARIMA + LSTM models and a
full-stack web dashboard.

---

## Quick Start (3 steps)

### Step 1 — Install dependencies
```bash
cd electricity_predictor
pip install flask pandas numpy scikit-learn statsmodels joblib
```

### Step 2 — Run the web app
```bash
python run.py
```
Then open **http://127.0.0.1:5000** in your browser.

### Step 3 — Use the dashboard
1. Click **"1. Generate Data"** (creates 2 years of synthetic hourly data)
2. Select **ARIMA model** → click **"2. Train Model"** (~30 seconds)
3. Click **"3. Evaluate"** to see MAE / RMSE / MAPE
4. Click **"⚡ Predict Now"** or adjust the weather sliders in real time

---

## One-command demo (auto setup + train + run)
```bash
python run.py --demo
```

## Terminal-only test (no browser needed)
```bash
python standalone_demo.py
```

## Enable LSTM (requires TensorFlow ~2 GB download)
```bash
python run.py --install --lstm
# Then select LSTM in the dropdown and train
```

---

## Project Structure
```
electricity_predictor/
├── app.py              # Flask web server + REST API
├── generate_data.py    # Synthetic dataset generator
├── arima_model.py      # SARIMA training, prediction, evaluation
├── lstm_model.py       # LSTM (TensorFlow) training + prediction
├── load_balancer.py    # Peak detection + suggestions logic
├── standalone_demo.py  # Terminal-only pipeline demo
├── run.py              # One-click launcher
├── requirements.txt    # Full dependency list
├── data/               # Generated CSV data (auto-created)
├── models/             # Saved model files (auto-created)
└── templates/
    └── index.html      # Web dashboard (dark theme)
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/generate_data` | Generate synthetic dataset |
| POST | `/api/train` | Train ARIMA or LSTM model |
| POST | `/api/predict` | Get 24-hour demand forecast |
| POST | `/api/evaluate` | Get model accuracy metrics |
| GET  | `/api/historical` | Last 7 days of demand data |
| GET  | `/api/status` | Check which models are trained |

### Example predict call
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"model":"simulated","temperature_c":44,"humidity_pct":70,"capacity_mw":2400}'
```

---

## Features
- **ARIMA (SARIMA)** — Seasonal time series model, works out of the box
- **LSTM** — Deep learning model for multi-feature demand forecasting
- **Simulated mode** — Physics-based model, no ML training needed
- **Real-time sliders** — Adjust temperature, humidity, grid capacity live
- **Peak detection** — Flags critical/high/moderate/low risk hours
- **Load suggestions** — Demand response, pricing, industrial deferral, solar
- **Historical chart** — 7-day demand vs temperature dual-axis view

---

## Tech Stack
- **Backend**: Python, Flask, statsmodels (ARIMA), TensorFlow/Keras (LSTM)
- **Frontend**: Vanilla JS, Chart.js, dark-theme CSS
- **Data**: pandas, numpy, scikit-learn
