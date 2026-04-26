import numpy as np
import pandas as pd
import joblib
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # suppress TF logs

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


LOOKBACK = 48        # use last 48 hours to predict next 24
FORECAST  = 24
FEATURES  = ["demand_mw", "temperature_c", "humidity_pct",
             "hour", "day_of_week", "month", "is_weekend", "heat_index"]


def load_data(filepath="data/electricity_data.csv"):
    df = pd.read_csv(filepath, parse_dates=["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def build_sequences(data, lookback=LOOKBACK, forecast=FORECAST):
    X, y = [], []
    for i in range(len(data) - lookback - forecast + 1):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback : i + lookback + forecast, 0])  # demand_mw only
    return np.array(X), np.array(y)


def train_lstm(df, model_path="models/lstm_model.keras",
               scaler_path="models/lstm_scaler.pkl", epochs=10):
    """
    Train an LSTM on multivariate electricity features.
    """
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
        from tensorflow.keras.callbacks import EarlyStopping
    except ImportError:
        print("[LSTM] TensorFlow not installed. Skipping LSTM training.")
        return None

    print("\n[LSTM] Preparing features...")
    feat_df = df[FEATURES].copy().fillna(method="ffill")
    raw = feat_df.values

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(raw)
    joblib.dump(scaler, scaler_path)

    X, y = build_sequences(scaled)
    split = int(len(X) * 0.85)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    print(f"  Train samples: {len(X_train)} | Val samples: {len(X_val)}")

    model = Sequential([
        Input(shape=(LOOKBACK, len(FEATURES))),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(FORECAST)
    ])
    model.compile(optimizer="adam", loss="mse")
    model.summary()

    es = EarlyStopping(patience=3, restore_best_weights=True)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=64,
        callbacks=[es],
        verbose=1
    )
    model.save(model_path)
    print(f"  Model saved -> {model_path}")
    return model


def predict_lstm(df, model_path="models/lstm_model.keras",
                 scaler_path="models/lstm_scaler.pkl"):
    """Predict next 24 hours using LSTM."""
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        print(f"[LSTM] Load error: {e}")
        return None

    scaler = joblib.load(scaler_path)
    feat_df = df[FEATURES].copy().fillna(method="ffill")
    raw = feat_df.tail(LOOKBACK).values
    scaled = scaler.transform(raw)

    X = scaled.reshape(1, LOOKBACK, len(FEATURES))
    pred_scaled = model.predict(X, verbose=0)[0]

    # Inverse-transform demand only (pad with zeros for other features)
    dummy = np.zeros((FORECAST, len(FEATURES)))
    dummy[:, 0] = pred_scaled
    pred_mw = scaler.inverse_transform(dummy)[:, 0]
    return [max(300, round(float(v), 2)) for v in pred_mw]


def evaluate_lstm(df, model_path="models/lstm_model.keras",
                  scaler_path="models/lstm_scaler.pkl"):
    predicted = predict_lstm(df, model_path, scaler_path)
    if predicted is None:
        return None
    actual = df["demand_mw"].tail(FORECAST).values
    mae  = mean_absolute_error(actual, predicted)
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
    train_lstm(df, epochs=10)
    metrics = evaluate_lstm(df)
    if metrics:
        print(f"\nEvaluation — MAE: {metrics['mae']} MW | RMSE: {metrics['rmse']} MW | MAPE: {metrics['mape']}%")
