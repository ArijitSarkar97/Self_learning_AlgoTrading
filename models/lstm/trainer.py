"""
LSTM trainer: prepares sequences, trains/fine-tunes the model,
saves checkpoint + scaler, and registers the model version.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler

from config.logging_config import get_logger, setup_logging
from config.settings import (
    LSTM_SEQUENCE_LEN,
    LSTM_FORECAST_BARS,
    SAVED_MODELS_DIR,
)
from data.features.indicators import get_feature_columns
from data.storage import database as db
from models.lstm.model import build_lstm_model

logger = get_logger(__name__)


# ── Sequence construction ────────────────────────────────────────────────────

def make_sequences(
    features: np.ndarray,
    targets: np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Slide a window of length seq_len over the feature array.
    X[i] = features[i : i+seq_len]
    y[i] = targets[i+seq_len]
    """
    X, y = [], []
    for i in range(len(features) - seq_len):
        X.append(features[i : i + seq_len])
        y.append(targets[i + seq_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def prepare_data(
    df: pd.DataFrame,
    seq_len: int = LSTM_SEQUENCE_LEN,
    forecast_bars: int = LSTM_FORECAST_BARS,
    scaler: MinMaxScaler | None = None,
    fit_scaler: bool = True,
) -> tuple[np.ndarray, np.ndarray, MinMaxScaler]:
    """
    Build X, y arrays from a feature DataFrame.

    Returns:
        X      : shape (samples, seq_len, n_features)
        y      : shape (samples,)  — 1 if price up after forecast_bars, else 0
        scaler : fitted MinMaxScaler
    """
    feat_cols = get_feature_columns()
    available = [c for c in feat_cols if c in df.columns]
    feature_df = df[available].copy()
    feature_df = feature_df.ffill().bfill().dropna()

    raw = feature_df.values.astype(np.float32)
    if scaler is None:
        scaler = MinMaxScaler(feature_range=(0, 1))
    if fit_scaler:
        scaled = scaler.fit_transform(raw)
    else:
        scaled = scaler.transform(raw)

    # Target: 1 if close N bars ahead > current close
    closes = df["close"].values[len(df) - len(feature_df):]
    targets = np.zeros(len(closes))
    for i in range(len(closes) - forecast_bars):
        targets[i] = 1 if closes[i + forecast_bars] > closes[i] else 0
    # Trim scaled to match valid target indices
    scaled = scaled[: len(closes) - forecast_bars]
    targets = targets[: len(closes) - forecast_bars]

    X, y = make_sequences(scaled, targets, seq_len)
    return X, y, scaler


# ── Training ─────────────────────────────────────────────────────────────────

def train(
    ticker: str,
    interval: str = "15m",
    epochs: int = 50,
    batch_size: int = 32,
    incremental: bool = False,
) -> dict:
    """
    Train (or incrementally fine-tune) the LSTM for a given ticker.

    Args:
        ticker      : e.g. 'RELIANCE.NS'
        interval    : data interval
        epochs      : number of training epochs
        batch_size  : mini-batch size
        incremental : if True, load existing champion and fine-tune

    Returns:
        dict with version, file paths, and validation accuracy
    """
    try:
        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    except ImportError:
        raise ImportError("TensorFlow not installed.")

    db.init_db()
    df = db.get_features(ticker, interval)
    if len(df) < LSTM_SEQUENCE_LEN + 50:
        raise ValueError(
            f"Not enough data for {ticker}: {len(df)} rows "
            f"(need >{LSTM_SEQUENCE_LEN + 50})"
        )

    logger.info("Preparing LSTM sequences for %s [%s] — %d rows", ticker, interval, len(df))
    X, y, scaler = prepare_data(df, fit_scaler=not incremental)

    # Walk-forward split: last 20% for validation
    split = int(len(X) * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    n_features = X.shape[2]
    ticker_dir = SAVED_MODELS_DIR / ticker.replace(".", "_")
    ticker_dir.mkdir(parents=True, exist_ok=True)

    version = db.next_model_version(ticker, "lstm")
    model_path = ticker_dir / f"lstm_v{version}.keras"
    scaler_path = ticker_dir / f"lstm_scaler_v{version}.pkl"

    if incremental:
        champion = db.get_champion_info(ticker, "lstm")
        if champion:
            model = tf.keras.models.load_model(champion["file_path"])
            logger.info("Fine-tuning existing LSTM champion v%d", champion["version"])
        else:
            model = build_lstm_model(n_features)
            logger.info("No champion found; training from scratch")
    else:
        model = build_lstm_model(n_features)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
        ModelCheckpoint(str(model_path), monitor="val_loss", save_best_only=True),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # Save scaler
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    val_acc = max(history.history.get("val_accuracy", [0.0]))
    logger.info("LSTM training complete — val_accuracy=%.4f", val_acc)

    return {
        "version": version,
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "val_accuracy": val_acc,
        "n_features": n_features,
    }


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    setup_logging()
    parser = argparse.ArgumentParser(description="Train LSTM for a ticker")
    parser.add_argument("ticker")
    parser.add_argument("--interval", default="15m")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--incremental", action="store_true")
    args = parser.parse_args()

    result = train(args.ticker, args.interval, args.epochs, incremental=args.incremental)
    print(result)
