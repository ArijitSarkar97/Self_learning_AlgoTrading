"""
Random Forest classifier for BUY / HOLD / SELL signal generation.

Target: forward N-bar return binned into:
  BUY  (>  RF_BUY_THRESHOLD %)
  SELL (< RF_SELL_THRESHOLD %)
  HOLD (in between)
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score

from config.logging_config import get_logger, setup_logging
from config.settings import (
    RF_FORWARD_BARS,
    RF_BUY_THRESHOLD,
    RF_SELL_THRESHOLD,
    SAVED_MODELS_DIR,
)
from data.features.indicators import get_feature_columns
from data.storage import database as db

logger = get_logger(__name__)

LABEL_BUY = 2
LABEL_HOLD = 1
LABEL_SELL = 0
LABEL_MAP = {LABEL_SELL: "SELL", LABEL_HOLD: "HOLD", LABEL_BUY: "BUY"}


def _get_model_path(ticker: str, version: int) -> Path:
    ticker_dir = SAVED_MODELS_DIR / ticker.replace(".", "_")
    ticker_dir.mkdir(parents=True, exist_ok=True)
    return ticker_dir / f"rf_v{version}.pkl"


def build_labels(df: pd.DataFrame, forward_bars: int = RF_FORWARD_BARS) -> pd.Series:
    """Create BUY / HOLD / SELL labels based on forward return."""
    fwd_return = df["close"].shift(-forward_bars) / df["close"] - 1
    labels = pd.Series(LABEL_HOLD, index=df.index)
    labels[fwd_return > RF_BUY_THRESHOLD] = LABEL_BUY
    labels[fwd_return < RF_SELL_THRESHOLD] = LABEL_SELL
    return labels


def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return the feature matrix used for RF training/inference."""
    feat_cols = get_feature_columns()
    available = [c for c in feat_cols if c in df.columns]
    return df[available].copy()


def train(
    ticker: str,
    interval: str = "15m",
    n_estimators: int = 200,
) -> dict:
    """
    Train a Random Forest classifier on the stored feature data.

    Uses a rolling 6-month window (or all available data if less).
    Walk-forward validation via TimeSeriesSplit.

    Returns:
        dict with version, accuracy, win_rate, file_path
    """
    db.init_db()
    df = db.get_features(ticker, interval)

    # Use last 6 months (~26 bars/day × 5 days × 26 weeks)
    max_rows = 26 * 5 * 26
    if len(df) > max_rows:
        df = df.tail(max_rows).reset_index(drop=True)

    if len(df) < 100:
        raise ValueError(f"Not enough data for RF training: {len(df)} rows")

    df = df.ffill().bfill().dropna()
    X = get_feature_matrix(df)
    y = build_labels(df)

    # Drop last RF_FORWARD_BARS rows (labels are NaN there)
    X = X.iloc[: -RF_FORWARD_BARS]
    y = y.iloc[: -RF_FORWARD_BARS]

    # Walk-forward CV for evaluation
    tscv = TimeSeriesSplit(n_splits=3)
    accuracies = []
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = clf.predict(X.iloc[val_idx])
        acc = accuracy_score(y.iloc[val_idx], preds)
        accuracies.append(acc)
        logger.debug("RF fold %d accuracy: %.3f", fold, acc)

    mean_acc = float(np.mean(accuracies))
    logger.info("RF cross-val accuracy for %s: %.3f", ticker, mean_acc)

    # Final model trained on all data
    final_clf = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    final_clf.fit(X, y)

    version = db.next_model_version(ticker, "rf")
    path = _get_model_path(ticker, version)
    with open(path, "wb") as f:
        pickle.dump(final_clf, f)

    logger.info("Saved RF v%d for %s → %s (acc=%.3f)", version, ticker, path, mean_acc)
    return {
        "version": version,
        "file_path": str(path),
        "cv_accuracy": mean_acc,
    }


def predict(ticker: str, df: pd.DataFrame | None = None) -> dict:
    """
    Predict BUY/HOLD/SELL for the most recent bar using the champion RF.

    Returns:
        dict with signal, probabilities {BUY, HOLD, SELL}, version
    """
    champion = db.get_champion_info(ticker, "rf")
    if not champion:
        return {"signal": "HOLD", "probabilities": {}, "version": None, "error": "No model"}

    path = Path(champion["file_path"])
    if not path.exists():
        return {"signal": "HOLD", "probabilities": {}, "version": None, "error": "File missing"}

    with open(path, "rb") as f:
        clf = pickle.load(f)

    if df is None:
        db.init_db()
        df = db.get_features(ticker, "15m", limit=100)

    if df.empty:
        return {"signal": "HOLD", "probabilities": {}, "version": None, "error": "No feature data"}

    df = df.ffill().bfill()
    X = get_feature_matrix(df)
    X_last = X.tail(1)

    try:
        proba = clf.predict_proba(X_last)[0]
        classes = clf.classes_
        prob_dict = {LABEL_MAP[int(c)]: float(p) for c, p in zip(classes, proba)}
        predicted_class = int(clf.predict(X_last)[0])
        signal = LABEL_MAP[predicted_class]
        confidence = float(proba[list(classes).index(predicted_class)])
    except Exception as exc:
        logger.error("RF predict error: %s", exc)
        return {"signal": "HOLD", "probabilities": {}, "version": champion["version"], "error": str(exc)}

    logger.debug("RF predict %s: %s (conf=%.3f)", ticker, signal, confidence)
    return {
        "signal": signal,
        "probabilities": prob_dict,
        "confidence": confidence,
        "version": champion["version"],
    }
