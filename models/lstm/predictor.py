"""Load LSTM champion and run inference on recent bars."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from config.logging_config import get_logger
from config.settings import LSTM_SEQUENCE_LEN, SAVED_MODELS_DIR
from data.features.indicators import get_feature_columns
from data.storage import database as db

logger = get_logger(__name__)


def _load_champion_artifacts(ticker: str):
    """Load the champion LSTM model and its scaler. Returns (model, scaler) or (None, None)."""
    try:
        import tensorflow as tf
    except ImportError:
        logger.warning("TensorFlow not installed — LSTM model unavailable.")
        return None, None

    champion = db.get_champion_info(ticker, "lstm")
    if not champion:
        logger.warning("No LSTM champion registered for %s", ticker)
        return None, None

    model_path = Path(champion["file_path"])
    if not model_path.exists():
        logger.error("LSTM model file not found: %s", model_path)
        return None, None

    # Scaler path: same dir, same version
    scaler_path = model_path.parent / model_path.name.replace(".keras", "").replace(
        "lstm_", "lstm_scaler_"
    ) + ".pkl"
    if not scaler_path.exists():
        # Try legacy naming
        scaler_path = Path(str(model_path).replace(".keras", "_scaler.pkl"))

    model = tf.keras.models.load_model(str(model_path))

    scaler = None
    if scaler_path.exists():
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
    else:
        logger.warning("Scaler not found for LSTM %s — predictions may be unreliable", ticker)

    return model, scaler


def predict(ticker: str, df: pd.DataFrame | None = None) -> dict:
    """
    Run LSTM inference on the most recent LSTM_SEQUENCE_LEN bars.

    Args:
        ticker : e.g. 'RELIANCE.NS'
        df     : optional pre-loaded feature DataFrame; if None, loads from DB

    Returns:
        dict with keys: signal ('BUY'|'SELL'), probability (0–1), version
    """
    model, scaler = _load_champion_artifacts(ticker)
    if model is None:
        return {"signal": "HOLD", "probability": 0.5, "version": None, "error": "No model"}

    if df is None:
        db.init_db()
        df = db.get_features(ticker, "15m", limit=LSTM_SEQUENCE_LEN + 10)

    if len(df) < LSTM_SEQUENCE_LEN:
        return {
            "signal": "HOLD",
            "probability": 0.5,
            "version": None,
            "error": f"Not enough rows: {len(df)}",
        }

    feat_cols = get_feature_columns()
    available = [c for c in feat_cols if c in df.columns]
    feature_df = df[available].tail(LSTM_SEQUENCE_LEN).copy()
    feature_df = feature_df.ffill().bfill()

    raw = feature_df.values.astype("float32")

    if scaler is not None:
        try:
            raw = scaler.transform(raw)
        except Exception as e:
            logger.warning("Scaler transform failed: %s — using raw values", e)

    X = raw[np.newaxis, :, :]  # shape: (1, seq_len, n_features)
    prob = float(model.predict(X, verbose=0)[0][0])

    signal = "BUY" if prob >= 0.5 else "SELL"
    champion = db.get_champion_info(ticker, "lstm")
    version = champion["version"] if champion else None

    logger.debug("LSTM predict %s: %s (prob=%.3f)", ticker, signal, prob)
    return {"signal": signal, "probability": prob, "version": version}
