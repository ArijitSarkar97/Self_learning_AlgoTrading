"""
HybridStrategy — Backtesting Engine
=====================================
Event-driven simulation (not purely vectorised) to correctly handle:
  - ATR trailing stop updates per bar
  - Multiple open trades (up to MAX_OPEN_TRADES)
  - Daily session resets (9:15–15:30 / 14:30–23:30)
  - Slippage and brokerage costs

Metrics produced
----------------
  win_rate, profit_factor, sharpe_ratio, sortino_ratio,
  max_drawdown_pct, total_pnl, total_return_pct,
  total_trades, avg_bars_held, equity_curve

Walk-forward optimisation
--------------------------
  ``WalkForwardOptimizer`` splits data into expanding windows,
  runs ``HybridBacktester`` on each, and returns aggregated metrics.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, time
from typing import Optional

import numpy as np
import pandas as pd

from .feature_engine import FeatureEngine
from .risk_manager import RiskManager, TradeRecord
from .strategy import HybridInstitutionalStrategy, BUY, SELL, HOLD

logger = logging.getLogger(__name__)

# ── Cost model ────────────────────────────────────────────────────────────────
DEFAULT_SLIPPAGE_PCT   = 0.0005   # 0.05%  per side
DEFAULT_BROKERAGE_PCT  = 0.0003   # 0.03%  per trade (Fyers / Zerodha flat)


@dataclass
class BacktestResult:
    """Structured container for a single backtest run."""

    ticker:            str
    interval:          str
    start_date:        str
    end_date:          str
    total_bars:        int   = 0
    total_trades:      int   = 0
    win_trades:        int   = 0
    loss_trades:       int   = 0
    win_rate:          float = 0.0
    total_pnl:         float = 0.0
    total_return_pct:  float = 0.0
    profit_factor:     float = 0.0
    sharpe_ratio:      float = 0.0
    sortino_ratio:     float = 0.0
    max_drawdown_pct:  float = 0.0
    avg_bars_held:     float = 0.0
    equity_curve:      list  = field(default_factory=list)
    trade_log:         list  = field(default_factory=list)
    ml_accuracy:       float = 0.0

    def summary(self) -> str:
        return (
            f"\n{'═'*58}\n"
            f"  BACKTEST RESULTS — {self.ticker} [{self.interval}]\n"
            f"  Period : {self.start_date}  →  {self.end_date}\n"
            f"{'─'*58}\n"
            f"  Trades        : {self.total_trades}  "
            f"(W:{self.win_trades} / L:{self.loss_trades})\n"
            f"  Win Rate      : {self.win_rate:.1%}\n"
            f"  Total PnL     : ₹{self.total_pnl:,.0f}  "
            f"({self.total_return_pct:.2%})\n"
            f"  Profit Factor : {self.profit_factor:.2f}\n"
            f"  Sharpe Ratio  : {self.sharpe_ratio:.3f}\n"
            f"  Sortino Ratio : {self.sortino_ratio:.3f}\n"
            f"  Max Drawdown  : {self.max_drawdown_pct:.1%}\n"
            f"  Avg Bars Held : {self.avg_bars_held:.1f}\n"
            f"  ML Accuracy   : {self.ml_accuracy:.1%}\n"
            f"{'═'*58}\n"
        )


class HybridBacktester:
    """
    Runs the HybridInstitutionalStrategy over historical data.

    Parameters
    ----------
    strategy   : HybridInstitutionalStrategy
    capital    : float   Starting capital (₹)
    slippage   : float   Slippage fraction per fill (each side)
    brokerage  : float   Brokerage fraction per trade (both sides combined)
    """

    def __init__(
        self,
        strategy: HybridInstitutionalStrategy,
        capital: float  = 500_000.0,
        slippage: float = DEFAULT_SLIPPAGE_PCT,
        brokerage: float = DEFAULT_BROKERAGE_PCT,
    ) -> None:
        self.strategy  = strategy
        self.capital   = capital
        self.slippage  = slippage
        self.brokerage = brokerage

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(
        self,
        df_raw: pd.DataFrame,
        ticker: str = "UNKNOWN",
        interval: str = "15m",
        train_ratio: float = 0.70,
    ) -> BacktestResult:
        """
        Full backtest with in-sample ML training.

        train_ratio : fraction of data used for ML training (walk-forward seam)
        """
        if df_raw is None or len(df_raw) < 60:
            logger.warning("Insufficient data for backtest (%d bars)", len(df_raw) if df_raw is not None else 0)
            return BacktestResult(ticker=ticker, interval=interval,
                                  start_date="", end_date="")

        # ── 1. Feature engineering ────────────────────────────────────────────
        fe = self.strategy.fe
        df = fe.compute_all(df_raw)
        if df.empty:
            return BacktestResult(ticker=ticker, interval=interval,
                                  start_date="", end_date="")

        split = int(len(df) * train_ratio)
        train_df = df.iloc[:split]
        test_df  = df.iloc[split:]

        # ── 2. Train ML on in-sample period ───────────────────────────────────
        ml_acc = 0.0
        if self.strategy.ml is not None and len(train_df) > 100:
            try:
                metrics = self.strategy.ml.train(train_df)
                ml_acc  = metrics.get("accuracy", 0.0)
                logger.info("ML trained: accuracy=%.3f  AUC=%.3f", ml_acc, metrics.get("auc", 0))
            except Exception as exc:
                logger.warning("ML training failed: %s", exc)

        # ── 3. Simulate trades on test period ─────────────────────────────────
        result = self._simulate(test_df, ticker, interval)
        result.ml_accuracy  = ml_acc
        result.total_bars   = len(test_df)
        result.start_date   = str(test_df.index[0].date()) if len(test_df) else ""
        result.end_date     = str(test_df.index[-1].date()) if len(test_df) else ""
        return result

    # ── Simulation engine ─────────────────────────────────────────────────────

    def _simulate(
        self, df: pd.DataFrame, ticker: str, interval: str
    ) -> BacktestResult:
        """Bar-by-bar simulation with per-trade accounting."""

        fe = self.strategy.fe
        risk = RiskManager(
            capital=self.capital,
            risk_pct=0.01,
            max_daily_loss=0.03,
            max_drawdown=0.10,
            max_open_trades=3,
        )

        equity_curve = [self.capital]
        trade_log    = []
        open_trades: list[TradeRecord] = []
        prev_day: Optional[date] = None

        feat_cols = fe.feature_cols

        for i in range(len(df)):
            row   = df.iloc[i]
            today = df.index[i].date()

            # Daily reset
            if today != prev_day:
                risk.new_day()
                prev_day = today

            close = float(row["close"])
            atr   = float(row.get(fe.atr_col, 0))

            # ── Update / close existing trades ────────────────────────────────
            to_close: list[TradeRecord] = []
            for trade in open_trades:
                trade.bars_held += 1
                # ATR trailing stop
                risk.update_trailing_stop(trade, close, atr)

                hit_sl = (trade.signal == BUY  and close <= trade.stop_loss) or \
                         (trade.signal == SELL and close >= trade.stop_loss)
                hit_tp = (trade.signal == BUY  and close >= trade.take_profit) or \
                         (trade.signal == SELL and close <= trade.take_profit)

                if hit_sl or hit_tp:
                    exit_price = (close * (1 - self.slippage)
                                  if trade.signal == BUY else close * (1 + self.slippage))
                    brok_cost  = (trade.entry + exit_price) * trade.qty * self.brokerage
                    pnl        = risk.close_trade(trade, exit_price,
                                                  reason="TP" if hit_tp else "SL")
                    pnl       -= brok_cost
                    trade_log.append({
                        "entry_time":  df.index[max(0, i - trade.bars_held)].isoformat(),
                        "exit_time":   df.index[i].isoformat(),
                        "signal":      trade.signal,
                        "ticker":      ticker,
                        "entry":       trade.entry,
                        "exit":        exit_price,
                        "pnl":         round(pnl, 2),
                        "bars_held":   trade.bars_held,
                        "reason":      "TP" if hit_tp else "SL",
                    })
                    to_close.append(trade)

            for t in to_close:
                if t in open_trades:
                    open_trades.remove(t)
                    risk._open_trades.remove(t) if t in risk._open_trades else None

            equity_curve.append(risk.equity)

            # ── Generate new signal if capacity allows ────────────────────────
            can, reason = risk.can_trade()
            if not can:
                continue

            # ML probability
            ml_prob = 0.5
            if self.strategy.ml is not None and self.strategy.ml._is_trained:
                try:
                    feats   = row[feat_cols].values.reshape(1, -1)
                    ml_prob = self.strategy.ml.predict_probability(feats)
                except Exception:
                    ml_prob = 0.5

            signal = self.strategy._signal_for_row(row, ml_prob)
            if signal == HOLD:
                continue

            # Entry with slippage
            entry = close * (1 + self.slippage) if signal == BUY else close * (1 - self.slippage)

            if signal == BUY:
                sl = entry - 1.5 * atr
                tp = entry + 3.0 * atr
            else:
                sl = entry + 1.5 * atr
                tp = entry - 3.0 * atr

            qty, cap_at_risk = risk.position_size(entry, sl, atr)
            if qty <= 0:
                continue

            trade = TradeRecord(
                signal=signal, ticker=ticker, entry=entry,
                stop_loss=sl, take_profit=tp, qty=qty,
                atr=atr, capital_at_risk=cap_at_risk,
            )
            risk.open_trade(trade)
            open_trades.append(trade)

        # ── Force-close any open trades at EOD ───────────────────────────────
        if len(df) > 0:
            last_close = float(df.iloc[-1]["close"])
            for trade in list(open_trades):
                exit_p = last_close
                pnl    = risk.close_trade(trade, exit_p, reason="EOD")
                trade_log.append({
                    "exit_time": df.index[-1].isoformat(),
                    "signal":    trade.signal,
                    "ticker":    ticker,
                    "entry":     trade.entry,
                    "exit":      exit_p,
                    "pnl":       round(pnl, 2),
                    "bars_held": trade.bars_held,
                    "reason":    "EOD",
                })

        equity_curve.append(risk.equity)

        # ── Metrics ───────────────────────────────────────────────────────────
        return self._compute_metrics(
            equity_curve, trade_log, ticker, interval, self.capital
        )

    @staticmethod
    def _compute_metrics(
        equity_curve: list,
        trade_log: list,
        ticker: str,
        interval: str,
        start_capital: float,
    ) -> BacktestResult:
        """Derive Sharpe, Sortino, profit-factor, max drawdown from equity curve."""
        res = BacktestResult(
            ticker=ticker,
            interval=interval,
            start_date="",
            end_date="",
            equity_curve=equity_curve,
            trade_log=trade_log,
        )

        if not trade_log:
            return res

        pnls  = [t["pnl"] for t in trade_log]
        wins  = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        res.total_trades   = len(pnls)
        res.win_trades     = len(wins)
        res.loss_trades    = len(losses)
        res.win_rate       = len(wins) / max(len(pnls), 1)
        res.total_pnl      = sum(pnls)
        res.total_return_pct = res.total_pnl / start_capital
        res.profit_factor  = abs(sum(wins)) / max(abs(sum(losses)), 1e-9)
        avg_bars           = [t.get("bars_held", 0) for t in trade_log]
        res.avg_bars_held  = float(np.mean(avg_bars)) if avg_bars else 0.0

        # Equity-curve bar returns for Sharpe/Sortino
        eq = np.array(equity_curve, dtype=float)
        bar_rets = np.diff(eq) / np.maximum(eq[:-1], 1)
        if len(bar_rets) > 1 and bar_rets.std() > 0:
            bars_per_year = 252 * (26 if "15m" in interval else 78)
            ann_factor    = np.sqrt(bars_per_year)
            res.sharpe_ratio  = float((bar_rets.mean() / bar_rets.std()) * ann_factor)
            down  = bar_rets[bar_rets < 0]
            d_std = down.std() if len(down) > 1 else 1e-9
            res.sortino_ratio = float((bar_rets.mean() / d_std) * ann_factor)

        # Max drawdown
        peak = np.maximum.accumulate(eq)
        dd   = (eq - peak) / np.maximum(peak, 1)
        res.max_drawdown_pct = float(abs(dd.min()))

        return res


# ── Walk-Forward Optimizer ────────────────────────────────────────────────────

class WalkForwardOptimizer:
    """
    Implements expanding-window walk-forward optimisation.

    Each window trains ML on [0 : train_end] and tests on [train_end : test_end].
    Windows progress forward in time to avoid look-ahead bias.

    Parameters
    ----------
    n_windows   : int   Number of walk-forward windows
    train_frac  : float Fraction of each window used for training (default 0.7)
    """

    def __init__(
        self,
        strategy: HybridInstitutionalStrategy,
        capital: float = 500_000.0,
        n_windows: int = 5,
        train_frac: float = 0.70,
    ) -> None:
        self.strategy   = strategy
        self.capital    = capital
        self.n_windows  = n_windows
        self.train_frac = train_frac

    def run(self, df_raw: pd.DataFrame, ticker: str = "UNKNOWN", interval: str = "15m") -> dict:
        """
        Run walk-forward over all windows and return aggregated results.
        """
        results = []
        window_size = len(df_raw) // self.n_windows

        for w in range(self.n_windows):
            start = w * window_size
            end   = start + window_size if w < self.n_windows - 1 else len(df_raw)
            chunk = df_raw.iloc[start:end].copy()
            if len(chunk) < 80:
                continue
            bt     = HybridBacktester(self.strategy, capital=self.capital)
            result = bt.run(chunk, ticker=ticker, interval=interval, train_ratio=self.train_frac)
            results.append({
                "window":         w + 1,
                "start":          result.start_date,
                "end":            result.end_date,
                "trades":         result.total_trades,
                "win_rate":       result.win_rate,
                "total_pnl":      result.total_pnl,
                "sharpe":         result.sharpe_ratio,
                "max_dd":         result.max_drawdown_pct,
                "profit_factor":  result.profit_factor,
                "ml_accuracy":    result.ml_accuracy,
            })
            logger.info("WF Window %d/%d: sharpe=%.2f  win_rate=%.1%%  pnl=₹%.0f",
                        w + 1, self.n_windows,
                        result.sharpe_ratio,
                        result.win_rate * 100,
                        result.total_pnl)

        if not results:
            return {"windows": [], "aggregate": {}}

        df_r = pd.DataFrame(results)
        agg  = {
            "avg_win_rate":      round(df_r["win_rate"].mean(), 4),
            "avg_sharpe":        round(df_r["sharpe"].mean(), 4),
            "avg_max_dd":        round(df_r["max_dd"].mean(), 4),
            "total_pnl":         round(df_r["total_pnl"].sum(), 2),
            "avg_profit_factor": round(df_r["profit_factor"].mean(), 4),
            "consistency":       round((df_r["total_pnl"] > 0).mean(), 4),
        }
        return {"windows": results, "aggregate": agg}
