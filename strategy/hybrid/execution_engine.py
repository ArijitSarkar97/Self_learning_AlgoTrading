"""
HybridStrategy — Execution Engine
====================================
Live intraday trading loop using the Fyers API.

Workflow (per tick cycle, every ``poll_interval`` seconds)
-----------------------------------------------------------
1. Check if market session is active
2. Fetch latest bars (Fyers historical or yfinance fallback)
3. Run FeatureEngine + HybridInstitutionalStrategy
4. If signal ≠ HOLD and RiskManager allows: place order via Fyers
5. Update open position trailing stops
6. Log all decisions to trade_log file

Safety features
---------------
- Dry-run mode (default): logs orders but does NOT place them
- Hard stops: respects RiskManager.can_trade() at every cycle
- Auto-exit all positions at session end
- Graceful keyboard interrupt handling
"""
from __future__ import annotations

import logging
import time as _time
from datetime import datetime
from pathlib import Path

import pytz

from .data_loader import DataLoader
from .feature_engine import FeatureEngine
from .ml_model import MLFilter
from .risk_manager import RiskManager, TradeRecord
from .strategy import HybridInstitutionalStrategy, BUY, SELL, HOLD

logger = logging.getLogger(__name__)
IST = pytz.timezone("Asia/Kolkata")

_DEFAULT_POLL_SEC = 60   # check every 60 seconds (one 15m bar = 900s)


class ExecutionEngine:
    """
    Live / paper-trading execution loop.

    Parameters
    ----------
    ticker        : str   e.g. "RELIANCE.NS" or "CRUDEOIL.MCX"
    interval      : str   "15m" | "5m"
    capital       : float Account capital in ₹
    dry_run       : bool  True = paper trade (log only), False = live orders
    poll_interval : int   Seconds between each strategy evaluation cycle
    ml_model_path : str | None  Path to saved MLFilter pickle (or None to train fresh)
    log_dir       : str   Directory for trade logs
    """

    def __init__(
        self,
        ticker: str,
        interval: str        = "15m",
        capital: float       = 500_000.0,
        dry_run: bool        = True,
        poll_interval: int   = _DEFAULT_POLL_SEC,
        ml_model_path: str | None = None,
        log_dir: str         = "logs/hybrid",
    ) -> None:
        self.ticker        = ticker
        self.interval      = interval
        self.capital       = capital
        self.dry_run       = dry_run
        self.poll_interval = poll_interval
        self.log_dir       = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # ── Build sub-components ───────────────────────────────────────────────
        self.loader = DataLoader(ticker, interval, days=10)
        self.fe     = FeatureEngine()
        self.risk   = RiskManager(capital=capital)

        # ML: load saved model or start untrained (will train on first run)
        if ml_model_path and Path(ml_model_path).exists():
            self.ml = MLFilter.load(ml_model_path)
            logger.info("ExecutionEngine: loaded ML model from %s", ml_model_path)
        else:
            self.ml = MLFilter(feature_cols=self.fe.feature_cols)

        self.strategy = HybridInstitutionalStrategy(
            feature_engine=self.fe,
            ml_filter=self.ml,
        )

        self._open_trades: list[TradeRecord] = []
        self._cycle = 0

    # ── Main loop ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """
        Begin the live trading loop. Blocks until session ends or Ctrl+C.
        """
        logger.info("ExecutionEngine: starting  ticker=%s  interval=%s  dry_run=%s",
                    self.ticker, self.interval, self.dry_run)
        mode = "PAPER" if self.dry_run else "LIVE"
        print(f"\n{'═'*60}")
        print(f"  HYBRID STRATEGY — {mode} MODE")
        print(f"  Ticker: {self.ticker}   Interval: {self.interval}")
        print(f"  Capital: ₹{self.capital:,.0f}   Poll: {self.poll_interval}s")
        print(f"{'═'*60}\n")

        try:
            # ── One-time ML warm-up ────────────────────────────────────────────
            self._warmup_ml()
            self.risk.new_day()

            while True:
                self._cycle += 1
                now = datetime.now(IST)
                logger.debug("Cycle %d @ %s", self._cycle, now.isoformat())

                if not self.loader.is_session_active:
                    if self._open_trades:
                        logger.info("Session ended — force-closing %d open trades",
                                    len(self._open_trades))
                        self._close_all_eod()
                    _time.sleep(30)
                    continue

                self._run_cycle()
                _time.sleep(self.poll_interval)

        except KeyboardInterrupt:
            print("\n[Interrupted] Closing all positions...")
            self._close_all_eod()
            self._print_summary()

    # ── Per-cycle logic ───────────────────────────────────────────────────────

    def _run_cycle(self) -> None:
        """Single evaluation: fetch → signal → manage open trades → enter new."""
        # Fetch live bars
        df_raw = self.loader.load_live_bars(n_bars=120)
        if df_raw is None or df_raw.empty:
            logger.warning("No data received this cycle")
            return

        # Run strategy
        sig = self.strategy.generate(df_raw)
        logger.info("[%s] signal=%s  conf=%.0f%%  ml=%.2f  rsi=%.1f",
                    self.ticker, sig.signal, sig.confidence * 100,
                    sig.ml_probability, sig.rsi)

        # Manage existing positions
        self._manage_open_trades(sig)

        # New entry check
        if sig.signal != HOLD:
            can, reason = self.risk.can_trade()
            if can:
                self._enter_trade(sig)
            else:
                logger.info("Trade blocked: %s", reason)

    def _manage_open_trades(self, sig) -> None:
        """Update trailing stops and close if SL/TP hit."""
        quote = self.loader.get_live_quote()
        ltp   = float(quote.get("ltp", sig.entry_price))
        atr   = sig.atr

        to_close = []
        for trade in self._open_trades:
            # Update trailing stop
            self.risk.update_trailing_stop(trade, ltp, atr)

            hit_sl = (trade.signal == BUY  and ltp <= trade.stop_loss) or \
                     (trade.signal == SELL and ltp >= trade.stop_loss)
            hit_tp = (trade.signal == BUY  and ltp >= trade.take_profit) or \
                     (trade.signal == SELL and ltp <= trade.take_profit)

            if hit_sl or hit_tp:
                reason = "TP" if hit_tp else "SL"
                self._exit_trade(trade, ltp, reason)
                to_close.append(trade)

        for t in to_close:
            self._open_trades.remove(t)

    def _enter_trade(self, sig) -> None:
        """Size and place (or log) a new trade."""
        qty, cap_at_risk = self.risk.position_size(
            sig.entry_price, sig.stop_loss, sig.atr
        )
        if qty <= 0:
            return

        side   = "BUY" if sig.signal == BUY else "SELL"
        symbol = self.ticker

        if not self.dry_run:
            order_id = self._place_fyers_order(symbol, side, qty, sig.entry_price)
        else:
            order_id = f"PAPER_{self._cycle:05d}"
            logger.info("PAPER ORDER | %s %s qty=%d @ ₹%.2f  SL=₹%.2f  TP=₹%.2f",
                        side, symbol, qty, sig.entry_price, sig.stop_loss, sig.take_profit)

        trade = TradeRecord(
            signal=sig.signal, ticker=symbol,
            entry=sig.entry_price, stop_loss=sig.stop_loss,
            take_profit=sig.take_profit, qty=qty,
            atr=sig.atr, capital_at_risk=cap_at_risk,
        )
        self.risk.open_trade(trade)
        self._open_trades.append(trade)
        self._log_trade("ENTER", trade, sig.entry_price, order_id=order_id,
                        rationale=sig.rationale)

    def _exit_trade(self, trade: TradeRecord, exit_price: float, reason: str) -> None:
        side   = "SELL" if trade.signal == BUY else "BUY"
        symbol = trade.ticker

        if not self.dry_run:
            order_id = self._place_fyers_order(symbol, side, trade.qty, exit_price)
        else:
            order_id = f"PAPER_EXIT_{self._cycle:05d}"
            logger.info("PAPER EXIT  | %s %s qty=%d @ ₹%.2f  reason=%s",
                        side, symbol, trade.qty, exit_price, reason)

        pnl = self.risk.close_trade(trade, exit_price, reason)
        self._log_trade("EXIT", trade, exit_price, order_id=order_id,
                        pnl=pnl, reason=reason)

    def _close_all_eod(self) -> None:
        """Force-close all open trades at last known price."""
        df = self.loader.load_live_bars(n_bars=2)
        last_price = float(df["close"].iloc[-1]) if df is not None and not df.empty else 0.0
        for trade in list(self._open_trades):
            self._exit_trade(trade, last_price, "EOD")
        self._open_trades.clear()

    # ── ML warm-up ────────────────────────────────────────────────────────────

    def _warmup_ml(self) -> None:
        """Train ML on as much historical data as possible if not already trained."""
        if self.ml._is_trained:
            return
        logger.info("Training ML filter on historical data...")
        loader = DataLoader(self.ticker, self.interval, days=59)
        df_raw = loader.load_historical()
        if df_raw is not None and len(df_raw) > 100:
            df = self.fe.compute_all(df_raw)
            if not df.empty:
                metrics = self.ml.train(df)
                logger.info("ML warm-up complete: acc=%.3f  AUC=%.3f",
                             metrics.get("accuracy", 0), metrics.get("auc", 0))

    # ── Fyers order placement ─────────────────────────────────────────────────

    def _place_fyers_order(
        self,
        symbol: str,
        side: str,
        qty: int,
        price: float,
    ) -> str:
        """
        Place an order via Fyers API.
        Returns order_id or "ERROR".
        """
        try:
            from strategy.order_manager import place_order
            result = place_order(
                ticker=symbol,
                signal=side,
                qty=qty,
                entry_price=price,
                dry_run=False,
            )
            return result.get("order_id", "UNKNOWN")
        except Exception as exc:
            logger.error("Fyers order placement failed: %s", exc)
            return "ERROR"

    # ── Logging ───────────────────────────────────────────────────────────────

    def _log_trade(
        self,
        action: str,
        trade: TradeRecord,
        price: float,
        order_id: str = "",
        pnl: float = 0.0,
        reason: str = "",
        rationale: str = "",
    ) -> None:
        now = datetime.now(IST).isoformat()
        log_path = self.log_dir / f"trades_{datetime.now(IST).date()}.csv"
        entry = (f"{now},{action},{trade.signal},{trade.ticker},"
                 f"{trade.entry:.2f},{price:.2f},{trade.qty},"
                 f"{pnl:.2f},{reason},{order_id},{rationale}\n")
        with open(log_path, "a") as f:
            if log_path.stat().st_size == 0:
                f.write("datetime,action,signal,ticker,entry,price,qty,"
                        "pnl,reason,order_id,rationale\n")
            f.write(entry)

    def _print_summary(self) -> None:
        s = self.risk.summary()
        print("\n" + "═" * 50)
        print("  TRADING SESSION SUMMARY")
        print("─" * 50)
        for k, v in s.items():
            print(f"  {k:<22}: {v}")
        print("═" * 50)
