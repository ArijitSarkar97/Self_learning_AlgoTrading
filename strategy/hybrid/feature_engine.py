"""
HybridStrategy — Feature Engine
================================
Computes all technical indicators and derived features required by the
Hybrid Institutional Strategy and its ML filter.

Features computed
-----------------
Trend           : EMA-20, EMA-50, EMA-diff, EMA-diff-pct
VWAP            : Daily-reset VWAP, price-vs-VWAP ratio
Momentum        : RSI-14, MACD histogram, MACD crossover signal
Volatility      : ATR-14, rolling ATR average, ATR-above-avg flag
Volume/OFlow    : volume_ratio, volume_spike flag, vol_delta, cum_delta
Price momentum  : 3-bar, 5-bar, 10-bar returns
Candle anatomy  : body, upper_shadow, lower_shadow
ML labels       : ml_target (directional), ml_target_bin (binary success)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ── Default parameters ────────────────────────────────────────────────────────
_DEFAULTS = dict(
    ema_fast=20,
    ema_slow=50,
    rsi_period=14,
    atr_period=14,
    macd_fast=12,
    macd_slow=26,
    macd_signal=9,
    volume_spike_mult=1.5,
    atr_roll_window=20,
    vol_avg_window=20,
    fwd_bars=4,          # bars ahead for ML target (4 × 15m = 1 hour)
)


class FeatureEngine:
    """
    Stateless feature transformer — call ``compute_all(df)`` to get an
    enriched DataFrame with all indicator columns appended.

    Parameters match ``_DEFAULTS`` above and can be overridden for
    hyperparameter optimisation.
    """

    def __init__(self, **kwargs) -> None:
        p = {**_DEFAULTS, **kwargs}
        self.ema_fast          = p["ema_fast"]
        self.ema_slow          = p["ema_slow"]
        self.rsi_period        = p["rsi_period"]
        self.atr_period        = p["atr_period"]
        self.macd_fast         = p["macd_fast"]
        self.macd_slow         = p["macd_slow"]
        self.macd_sig          = p["macd_signal"]
        self.volume_spike_mult = p["volume_spike_mult"]
        self.atr_roll_window   = p["atr_roll_window"]
        self.vol_avg_window    = p["vol_avg_window"]
        self.fwd_bars          = p["fwd_bars"]

    # ── Public API ────────────────────────────────────────────────────────────

    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return a copy of ``df`` with all feature columns appended.
        Drops rows with NaN (warm-up period).
        """
        out = df.copy()
        out = self._add_ema(out)
        out = self._add_vwap(out)
        out = self._add_rsi(out)
        out = self._add_macd(out)
        out = self._add_atr(out)
        out = self._add_volume(out)
        out = self._add_momentum(out)
        out = self._add_candle(out)
        out = self._add_ml_label(out)
        out.dropna(subset=self.feature_cols, inplace=True)
        return out

    # ── EMA ───────────────────────────────────────────────────────────────────

    def _add_ema(self, df: pd.DataFrame) -> pd.DataFrame:
        df[f"ema_{self.ema_fast}"] = df["close"].ewm(span=self.ema_fast, adjust=False).mean()
        df[f"ema_{self.ema_slow}"] = df["close"].ewm(span=self.ema_slow, adjust=False).mean()
        df["ema_diff"]     = df[f"ema_{self.ema_fast}"] - df[f"ema_{self.ema_slow}"]
        df["ema_diff_pct"] = df["ema_diff"] / df[f"ema_{self.ema_slow}"].replace(0, np.nan)
        return df

    # ── VWAP (daily reset) ────────────────────────────────────────────────────

    def _add_vwap(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        dates = df.index.date
        tp    = (df["high"] + df["low"] + df["close"]) / 3.0
        tv    = tp * df["volume"]

        cum_tv = tv.groupby(dates).cumsum()
        cum_v  = df["volume"].groupby(dates).cumsum()
        df["vwap"]         = cum_tv / cum_v.replace(0, np.nan)
        df["price_vs_vwap"] = (df["close"] - df["vwap"]) / df["vwap"].replace(0, np.nan)
        return df

    # ── RSI ───────────────────────────────────────────────────────────────────

    def _add_rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        delta = df["close"].diff()
        gain  = delta.clip(lower=0)
        loss  = (-delta).clip(lower=0)
        avg_g = gain.ewm(com=self.rsi_period - 1, adjust=False).mean()
        avg_l = loss.ewm(com=self.rsi_period - 1, adjust=False).mean()
        rs    = avg_g / avg_l.replace(0, np.nan)
        df[f"rsi_{self.rsi_period}"] = 100.0 - 100.0 / (1.0 + rs)
        return df

    # ── MACD ──────────────────────────────────────────────────────────────────

    def _add_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        ema_f = df["close"].ewm(span=self.macd_fast, adjust=False).mean()
        ema_s = df["close"].ewm(span=self.macd_slow, adjust=False).mean()
        df["macd"]        = ema_f - ema_s
        df["macd_signal"] = df["macd"].ewm(span=self.macd_sig, adjust=False).mean()
        df["macd_hist"]   = df["macd"] - df["macd_signal"]
        prev_hist         = df["macd_hist"].shift(1)
        df["macd_cross"]  = np.where(
            (df["macd_hist"] > 0) & (prev_hist <= 0),  1,
            np.where((df["macd_hist"] < 0) & (prev_hist >= 0), -1, 0),
        ).astype(np.int8)
        return df

    # ── ATR ───────────────────────────────────────────────────────────────────

    def _add_atr(self, df: pd.DataFrame) -> pd.DataFrame:
        prev_close = df["close"].shift(1)
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"]  - prev_close).abs(),
        ], axis=1).max(axis=1)
        col = f"atr_{self.atr_period}"
        df[col]             = tr.ewm(com=self.atr_period - 1, adjust=False).mean()
        df["atr_roll_avg"]  = df[col].rolling(self.atr_roll_window).mean()
        df["atr_above_avg"] = (df[col] > df["atr_roll_avg"]).astype(np.int8)
        df["atr_pct"]       = df[col] / df["close"].replace(0, np.nan)
        return df

    # ── Volume & Order-Flow ───────────────────────────────────────────────────

    def _add_volume(self, df: pd.DataFrame) -> pd.DataFrame:
        df["vol_avg"] = df["volume"].rolling(self.vol_avg_window).mean()
        df["volume_ratio"] = df["volume"] / df["vol_avg"].replace(0, np.nan)
        df["volume_spike"] = (df["volume_ratio"] >= self.volume_spike_mult).astype(np.int8)

        # Volume delta = (close - open) × volume  (buying/selling pressure proxy)
        df["vol_delta"]      = (df["close"] - df["open"]) * df["volume"]
        df["vol_delta_norm"] = df["vol_delta"] / (df["vol_avg"].replace(0, np.nan) * df["close"].replace(0, np.nan))

        # Cumulative intraday delta (daily order-flow imbalance)
        dates           = df.index.date
        df["cum_delta"] = df["vol_delta"].groupby(dates).cumsum()

        # Directional volume confirmation
        df["bull_volume"] = ((df["volume_spike"] == 1) & (df["close"] > df["open"])).astype(np.int8)
        df["bear_volume"] = ((df["volume_spike"] == 1) & (df["close"] < df["open"])).astype(np.int8)
        return df

    # ── Price Momentum ────────────────────────────────────────────────────────

    def _add_momentum(self, df: pd.DataFrame) -> pd.DataFrame:
        for n in (3, 5, 10):
            df[f"mom_{n}"] = df["close"].pct_change(n)
        return df

    # ── Candle anatomy ────────────────────────────────────────────────────────

    def _add_candle(self, df: pd.DataFrame) -> pd.DataFrame:
        df["candle_body"]    = (df["close"] - df["open"]) / df["open"].replace(0, np.nan)
        body_top             = df[["close", "open"]].max(axis=1)
        body_bot             = df[["close", "open"]].min(axis=1)
        df["upper_shadow"]   = (df["high"] - body_top) / df["close"].replace(0, np.nan)
        df["lower_shadow"]   = (body_bot - df["low"])  / df["close"].replace(0, np.nan)
        return df

    # ── ML Labels ─────────────────────────────────────────────────────────────

    def _add_ml_label(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Forward-return label: 1 if trade moves > 0.5×ATR in the right direction
        within ``fwd_bars`` bars, else 0.
        """
        fwd_ret = df["close"].pct_change(self.fwd_bars).shift(-self.fwd_bars)
        atr_pct = df[f"atr_{self.atr_period}"] / df["close"].replace(0, np.nan)
        df["ml_target"]     = np.where(fwd_ret > atr_pct * 0.5, 1, 0)
        df["ml_target_bin"] = df["ml_target"]   # alias kept for clarity
        return df

    # ── ML feature column list ────────────────────────────────────────────────

    @property
    def feature_cols(self) -> list[str]:
        """Ordered list of feature columns used by the ML model."""
        return [
            "ema_diff_pct",
            f"rsi_{self.rsi_period}",
            "macd_hist",
            "volume_ratio",
            f"atr_{self.atr_period}",
            "mom_3",
            "mom_5",
            "mom_10",
            "price_vs_vwap",
            "vol_delta_norm",
            "candle_body",
        ]

    @property
    def atr_col(self) -> str:
        return f"atr_{self.atr_period}"

    @property
    def rsi_col(self) -> str:
        return f"rsi_{self.rsi_period}"

    @property
    def ema_fast_col(self) -> str:
        return f"ema_{self.ema_fast}"

    @property
    def ema_slow_col(self) -> str:
        return f"ema_{self.ema_slow}"
