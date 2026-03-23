"""
HybridStrategy — ML Filter
============================
Trains a RandomForest (default) or XGBoost classifier to predict
the probability that the current bar will yield a profitable trade.

Only bars where ``predict_probability() >= 0.65`` pass the ML gate.

Model input features (11 total)
---------------------------------
ema_diff_pct    : EMA-20 minus EMA-50, normalised by EMA-50
rsi_14          : RSI(14) value
macd_hist       : MACD histogram
volume_ratio    : current volume / 20-bar average volume
atr_14          : ATR(14) in price units
mom_3/5/10      : 3-, 5-, 10-bar price returns
price_vs_vwap   : (close - VWAP) / VWAP
vol_delta_norm  : normalised volume delta
candle_body     : (close - open) / open

Label
-----
ml_target_bin (1 = trade succeeds, 0 = does not)
"""
from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Optional XGBoost import (falls back to RandomForest) ─────────────────────
try:
    from xgboost import XGBClassifier as _XGB
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


class MLFilter:
    """
    Probability-based trade filter using a scikit-learn Pipeline
    (StandardScaler + RandomForest or XGBoost).

    Parameters
    ----------
    model_type      : "rf" | "xgb"   Classifier backend
    n_estimators    : int             Trees (RF) or boosting rounds (XGB)
    min_probability : float           Gate threshold (default 0.65)
    n_cv_splits     : int             TimeSeriesSplit folds for validation
    feature_cols    : list[str]       Ordered feature column names
    """

    def __init__(
        self,
        model_type: str      = "rf",
        n_estimators: int    = 200,
        min_probability: float = 0.65,
        n_cv_splits: int     = 5,
        feature_cols: Optional[list] = None,
        random_state: int    = 42,
    ) -> None:
        self.model_type      = model_type if (_HAS_XGB or model_type == "rf") else "rf"
        self.n_estimators    = n_estimators
        self.min_probability = min_probability
        self.n_cv_splits     = n_cv_splits
        self.feature_cols    = feature_cols or self._default_features()
        self.random_state    = random_state
        self._pipeline: Optional[Pipeline] = None
        self._is_trained: bool = False
        self._last_metrics: dict = {}

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, df: pd.DataFrame, label_col: str = "ml_target_bin") -> dict:
        """
        Fit the ML pipeline on ``df`` (output of FeatureEngine.compute_all).

        Returns a metrics dict including accuracy, AUC, CV-accuracy.
        """
        available = [c for c in self.feature_cols if c in df.columns]
        if not available:
            raise ValueError("No feature columns found in DataFrame. Run FeatureEngine first.")

        valid_mask = df[available + [label_col]].notna().all(axis=1)
        X = df.loc[valid_mask, available].values.astype(np.float64)
        y = df.loc[valid_mask, label_col].values.astype(np.int32)

        if len(np.unique(y)) < 2:
            logger.warning("Only one class in labels — cannot train ML model meaningfully")
            return {"error": "single_class"}

        logger.info("Training MLFilter: %d samples, features=%d, class_balance=%.2f%%",
                    len(X), X.shape[1], 100 * y.mean())

        clf = self._build_classifier()
        self._pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    clf),
        ])

        # Walk-forward cross-validation (time-series aware)
        tscv  = TimeSeriesSplit(n_splits=self.n_cv_splits)
        cv_accs = []
        for train_idx, val_idx in tscv.split(X):
            self._pipeline.fit(X[train_idx], y[train_idx])
            preds = self._pipeline.predict(X[val_idx])
            cv_accs.append(accuracy_score(y[val_idx], preds))

        # Final fit on ALL data
        self._pipeline.fit(X, y)
        self._is_trained = True

        # Metrics on full training set (in-sample)
        y_pred    = self._pipeline.predict(X)
        y_proba   = self._pipeline.predict_proba(X)[:, 1]
        acc       = accuracy_score(y, y_pred)
        try:
            auc   = roc_auc_score(y, y_proba)
        except Exception:
            auc   = float("nan")

        metrics = {
            "accuracy":    round(acc, 4),
            "auc":         round(auc, 4),
            "cv_accuracy": round(float(np.mean(cv_accs)), 4),
            "cv_std":      round(float(np.std(cv_accs)), 4),
            "n_samples":   len(X),
            "n_features":  X.shape[1],
            "class_balance": round(float(y.mean()), 4),
            "report":      classification_report(y, y_pred, output_dict=True),
        }
        self._last_metrics = metrics
        logger.info("MLFilter trained: acc=%.3f  AUC=%.3f  CV=%.3f±%.3f",
                    acc, auc, metrics["cv_accuracy"], metrics["cv_std"])
        return metrics

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_probability(self, features: np.ndarray) -> float:
        """
        Return the probability (0–1) that the trade will succeed.
        ``features`` must be a 1×N array matching ``self.feature_cols``.
        """
        if not self._is_trained or self._pipeline is None:
            return 0.5   # neutral fallback
        try:
            prob = self._pipeline.predict_proba(features)[0][1]
            return float(np.clip(prob, 0.0, 1.0))
        except Exception as exc:
            logger.debug("MLFilter.predict_probability error: %s", exc)
            return 0.5

    def filter_signal(self, signal: str, features: np.ndarray) -> tuple[str, float]:
        """
        Return (signal_or_HOLD, probability).
        Signal is passed through only when probability >= min_probability.
        """
        from .strategy import HOLD
        prob = self.predict_probability(features)
        if signal != HOLD and prob >= self.min_probability:
            return signal, prob
        return HOLD, prob

    # ── Feature importance ────────────────────────────────────────────────────

    def feature_importance(self, df: pd.DataFrame, label_col: str = "ml_target_bin") -> pd.DataFrame:
        """Return a sorted DataFrame of feature importances (Gini impurity)."""
        if not self._is_trained:
            raise RuntimeError("Model not trained yet. Call train() first.")
        clf = self._pipeline.named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            imp = clf.feature_importances_
        else:
            imp = np.zeros(len(self.feature_cols))
        return (
            pd.DataFrame({"feature": self.feature_cols, "importance": imp})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    # ── Serialisation ─────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Persist the trained pipeline to a pickle file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pipeline":     self._pipeline,
            "feature_cols": self.feature_cols,
            "min_prob":     self.min_probability,
            "metrics":      self._last_metrics,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        logger.info("MLFilter saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "MLFilter":
        """Load a previously saved MLFilter from pickle."""
        with open(path, "rb") as f:
            payload = pickle.load(f)
        obj = cls(
            feature_cols=payload["feature_cols"],
            min_probability=payload.get("min_prob", 0.65),
        )
        obj._pipeline    = payload["pipeline"]
        obj._is_trained  = True
        obj._last_metrics = payload.get("metrics", {})
        logger.info("MLFilter loaded from %s", path)
        return obj

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _build_classifier(self):
        if self.model_type == "xgb" and _HAS_XGB:
            return _XGB(
                n_estimators=self.n_estimators,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=self.random_state,
                n_jobs=-1,
            )
        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=-1,
        )

    @staticmethod
    def _default_features() -> list[str]:
        return [
            "ema_diff_pct",
            "rsi_14",
            "macd_hist",
            "volume_ratio",
            "atr_14",
            "mom_3",
            "mom_5",
            "mom_10",
            "price_vs_vwap",
            "vol_delta_norm",
            "candle_body",
        ]
