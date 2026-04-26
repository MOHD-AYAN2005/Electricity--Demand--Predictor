import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_error, mean_squared_error


def load_data(filepath="data/electricity_data.csv"):
    df = pd.read_csv(filepath, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def check_stationarity(series):
    result = adfuller(series.dropna())
    print(f"  ADF Statistic: {result[0]:.4f}")
    print(f"  p-value: {result[1]:.4f}")
    return result[1] < 0.05  # stationary if p < 0.05


def train_arima(df, model_path="models/arima_model.pkl"):
    """
    Train a SARIMA(1,1,1)(1,1,1,24) model on hourly electricity demand.
    Uses last 60 days of data for speed.
    """
    print("\n[ARIMA] Preparing data...")
    # Use last 60 days for training speed; use full data in production
    recent = df.tail(60 * 24).copy()
    series = recent["demand_mw"].values

    print("[ARIMA] Checking stationarity...")
    is_stationary = check_stationarity(pd.Series(series))
    print(f"  Stationary: {is_stationary}")

    print("[ARIMA] Training SARIMA(1,1,1)(1,0,1,24)...")
    model = SARIMAX(
        series,
        order=(1, 1, 1),
        seasonal_order=(1, 0, 1, 24),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    result = model.fit(disp=False, maxiter=100)
    print(f"  AIC: {result.aic:.2f}")

    joblib.dump(result, model_path)
    print(f"  Model saved -> {model_path}")
    return result


def predict_arima(model_path="models/arima_model.pkl", hours=24):
    """Return next `hours` demand predictions from the ARIMA model."""
    model = joblib.load(model_path)
    forecast = model.forecast(steps=hours)
    return [max(300, round(float(v), 2)) for v in forecast]


def evaluate_arima(df, model_path="models/arima_model.pkl"):
    """Quick evaluation on the last 24 hours."""
    model = joblib.load(model_path)
    actual = df["demand_mw"].tail(24).values
    predicted = model.forecast(steps=24)
    predicted = [max(300, float(v)) for v in predicted]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual - np.array(predicted)) / actual)) * 100

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape": round(mape, 2),
        "actual": list(actual.round(2)),
        "predicted": [round(p, 2) for p in predicted]
    }


if __name__ == "__main__":
    df = load_data()
    train_arima(df)
    metrics = evaluate_arima(df)
    print(f"\nEvaluation — MAE: {metrics['mae']} MW | RMSE: {metrics['rmse']} MW | MAPE: {metrics['mape']}%")
