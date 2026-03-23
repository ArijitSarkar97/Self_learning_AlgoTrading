"""
HybridStrategy — Main Entry Point
====================================
Provides a CLI for all strategy modes:

  backtest   : Run historical backtest with ML training + metrics
  live       : Start live / paper trading loop
  optimize   : Walk-forward optimisation across multiple windows
  scan       : One-shot signal generation (no live loop)
  importance : Show ML feature importance table

Usage
-----
::

    # Backtest RELIANCE.NS on 15m bars (59 days)
    python -m strategy.hybrid.main --ticker RELIANCE.NS --mode backtest

    # Backtest CRUDEOIL with crude session filter
    python -m strategy.hybrid.main --ticker CRUDEOIL.MCX --mode backtest --days 59

    # Paper trading (dry run)
    python -m strategy.hybrid.main --ticker NIFTY50.NS --mode live --dry-run

    # Live trading (real orders via Fyers)
    python -m strategy.hybrid.main --ticker RELIANCE.NS --mode live --no-dry-run

    # Walk-forward optimisation
    python -m strategy.hybrid.main --ticker HDFCBANK.NS --mode optimize --windows 5

    # One-shot signal scan
    python -m strategy.hybrid.main --ticker GOLD.MCX --mode scan
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("hybrid.main")


def _build_strategy(ml_model_path: str | None, feature_kwargs: dict):
    from .feature_engine import FeatureEngine
    from .ml_model import MLFilter
    from .strategy import HybridInstitutionalStrategy

    fe = FeatureEngine(**feature_kwargs)
    ml = None
    if ml_model_path and Path(ml_model_path).exists():
        ml = MLFilter.load(ml_model_path)
    else:
        ml = MLFilter(feature_cols=fe.feature_cols)

    return HybridInstitutionalStrategy(feature_engine=fe, ml_filter=ml), fe, ml


# ── Mode: BACKTEST ─────────────────────────────────────────────────────────────

def run_backtest(args: argparse.Namespace) -> None:
    from .data_loader import DataLoader
    from .backtester import HybridBacktester
    from .feature_engine import FeatureEngine
    from .ml_model import MLFilter
    from .strategy import HybridInstitutionalStrategy

    print(f"\nLoading data for {args.ticker} [{args.interval}]  ({args.days} days)…")
    loader = DataLoader(args.ticker, args.interval, days=args.days)
    df_raw = loader.load_historical()

    if df_raw is None or df_raw.empty:
        print("ERROR: No data returned. Check ticker and network.")
        sys.exit(1)

    print(f"  Loaded {len(df_raw)} bars  "
          f"({df_raw.index[0].strftime('%Y-%m-%d')} – {df_raw.index[-1].strftime('%Y-%m-%d')})")

    fe = FeatureEngine()
    ml = MLFilter(feature_cols=fe.feature_cols)
    strategy = HybridInstitutionalStrategy(feature_engine=fe, ml_filter=ml)

    print("\nRunning backtest…")
    bt = HybridBacktester(
        strategy=strategy,
        capital=args.capital,
        slippage=args.slippage,
        brokerage=args.brokerage,
    )
    result = bt.run(df_raw, ticker=args.ticker, interval=args.interval,
                    train_ratio=args.train_ratio)

    print(result.summary())

    # Export trade log
    if result.trade_log:
        log_df = pd.DataFrame(result.trade_log)
        out    = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        log_df.to_csv(out, index=False)
        print(f"Trade log saved → {out}")

    # Equity curve (simple text chart)
    _print_equity_curve(result.equity_curve, args.capital)


# ── Mode: LIVE / PAPER ────────────────────────────────────────────────────────

def run_live(args: argparse.Namespace) -> None:
    from .execution_engine import ExecutionEngine

    engine = ExecutionEngine(
        ticker=args.ticker,
        interval=args.interval,
        capital=args.capital,
        dry_run=args.dry_run,
        poll_interval=args.poll,
        ml_model_path=args.ml_model,
        log_dir=str(Path(args.output).parent / "live"),
    )
    engine.start()


# ── Mode: OPTIMIZE ────────────────────────────────────────────────────────────

def run_optimize(args: argparse.Namespace) -> None:
    from .data_loader import DataLoader
    from .backtester import WalkForwardOptimizer
    from .feature_engine import FeatureEngine
    from .ml_model import MLFilter
    from .strategy import HybridInstitutionalStrategy

    print(f"\nWalk-Forward Optimisation — {args.ticker}  [{args.windows} windows]")
    loader = DataLoader(args.ticker, args.interval, days=args.days)
    df_raw = loader.load_historical()

    if df_raw is None or df_raw.empty:
        print("ERROR: No data."); sys.exit(1)

    fe       = FeatureEngine()
    ml       = MLFilter(feature_cols=fe.feature_cols)
    strategy = HybridInstitutionalStrategy(feature_engine=fe, ml_filter=ml)

    wf     = WalkForwardOptimizer(strategy, capital=args.capital, n_windows=args.windows)
    report = wf.run(df_raw, ticker=args.ticker, interval=args.interval)

    print("\n  Walk-Forward Window Results:")
    print(f"  {'Win':>4} {'Sharpe':>8} {'MaxDD':>7} {'PnL':>12} {'PF':>6}")
    print("  " + "─" * 46)
    for w in report["windows"]:
        print(f"  {w['window']:>4}  "
              f"{w['win_rate']:>6.1%}  "
              f"{w['sharpe']:>7.3f}  "
              f"{w['max_dd']:>6.1%}  "
              f"₹{w['total_pnl']:>10,.0f}  "
              f"{w['profit_factor']:>5.2f}")

    agg = report["aggregate"]
    print(f"\n  AGGREGATE:")
    print(f"    Avg Win Rate   : {agg['avg_win_rate']:.1%}")
    print(f"    Avg Sharpe     : {agg['avg_sharpe']:.3f}")
    print(f"    Avg Max DD     : {agg['avg_max_dd']:.1%}")
    print(f"    Total PnL      : ₹{agg['total_pnl']:,.0f}")
    print(f"    Profit Factor  : {agg['avg_profit_factor']:.2f}")
    print(f"    Consistency    : {agg['consistency']:.0%} windows profitable\n")


# ── Mode: SCAN ────────────────────────────────────────────────────────────────

def run_scan(args: argparse.Namespace) -> None:
    from .data_loader import DataLoader
    from .feature_engine import FeatureEngine
    from .ml_model import MLFilter
    from .strategy import HybridInstitutionalStrategy

    print(f"\nGenerating signal for {args.ticker} [{args.interval}]…")
    loader = DataLoader(args.ticker, args.interval, days=20)
    df_raw = loader.load_historical()

    if df_raw is None or df_raw.empty:
        print("ERROR: No data."); return

    fe  = FeatureEngine()
    ml  = MLFilter(feature_cols=fe.feature_cols)

    # Quick ML train on available data
    try:
        df_feat = fe.compute_all(df_raw)
        if len(df_feat) > 80:
            ml.train(df_feat)
    except Exception as exc:
        logger.debug("Quick ML train skipped: %s", exc)

    strategy = HybridInstitutionalStrategy(feature_engine=fe, ml_filter=ml)
    sig = strategy.generate(df_raw)

    print(f"\n{'═'*56}")
    print(f"  SIGNAL REPORT — {args.ticker}  [{args.interval}]")
    print(f"{'─'*56}")
    print(f"  Signal       : {sig.signal}")
    print(f"  Confidence   : {sig.confidence:.0%}")
    print(f"  Entry Price  : ₹{sig.entry_price:,.2f}")
    print(f"  Stop Loss    : ₹{sig.stop_loss:,.2f}")
    print(f"  Take Profit  : ₹{sig.take_profit:,.2f}")
    print(f"  ML Prob      : {sig.ml_probability:.2f}")
    print(f"  RSI(14)      : {sig.rsi:.1f}")
    print(f"  MACD Hist    : {sig.macd_hist:+.4f}")
    print(f"  VWAP         : ₹{sig.vwap:,.2f}")
    print(f"  Volume Ratio : {sig.volume_ratio:.2f}x")
    print(f"{'─'*56}")
    print(f"  Passed : {', '.join(sig.filters_passed) or 'none'}")
    print(f"  Failed : {', '.join(sig.filters_failed) or 'none'}")
    print(f"{'═'*56}\n")


# ── Mode: FEATURE IMPORTANCE ──────────────────────────────────────────────────

def run_importance(args: argparse.Namespace) -> None:
    from .data_loader import DataLoader
    from .feature_engine import FeatureEngine
    from .ml_model import MLFilter

    loader = DataLoader(args.ticker, args.interval, days=args.days)
    df_raw = loader.load_historical()
    if df_raw is None or df_raw.empty:
        print("No data."); return

    fe = FeatureEngine()
    df = fe.compute_all(df_raw)
    ml = MLFilter(feature_cols=fe.feature_cols)
    ml.train(df)

    imp = ml.feature_importance(df)
    print(f"\n  Feature Importance — {args.ticker}")
    print(f"  {'Feature':<22} {'Importance':>12}")
    print("  " + "─" * 36)
    for _, row in imp.iterrows():
        bar = "█" * int(row["importance"] * 80)
        print(f"  {row['feature']:<22} {row['importance']:>8.4f}  {bar}")
    print()


# ── Utility: ASCII equity curve ───────────────────────────────────────────────

def _print_equity_curve(curve: list, start: float, width: int = 60) -> None:
    if len(curve) < 2:
        return
    import numpy as np
    eq   = np.array(curve)
    mn, mx = eq.min(), eq.max()
    if mx == mn:
        return
    norm  = ((eq - mn) / (mx - mn) * (width - 1)).astype(int)
    h     = 10
    grid  = [[" "] * width for _ in range(h)]
    for x, v in enumerate(norm):
        row = h - 1 - int(v / (width - 1) * (h - 1))
        col = min(x * width // len(norm), width - 1)
        grid[row][col] = "·"
    pct = (curve[-1] - start) / start * 100
    print(f"\n  Equity Curve  (start=₹{start:,.0f}  end=₹{curve[-1]:,.0f}  {pct:+.1f}%)")
    print("  ┌" + "─" * width + "┐")
    for row in grid:
        print("  │" + "".join(row) + "│")
    print("  └" + "─" * width + "┘")
    print()


# ── CLI argument parser ───────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m strategy.hybrid.main",
        description="Hybrid Institutional Trading Strategy",
    )
    p.add_argument("--ticker",      default="RELIANCE.NS", help="Ticker symbol")
    p.add_argument("--interval",    default="15m",         help="Bar interval (5m/15m/30m)")
    p.add_argument("--days",        type=int, default=59,  help="Historical lookback days")
    p.add_argument("--capital",     type=float, default=500_000, help="Starting capital ₹")
    p.add_argument("--mode",        choices=["backtest","live","optimize","scan","importance"],
                   default="backtest")
    p.add_argument("--dry-run",     action="store_true", default=True,
                   help="Paper trade (no real orders)")
    p.add_argument("--no-dry-run",  dest="dry_run", action="store_false",
                   help="Enable REAL order placement")
    p.add_argument("--windows",     type=int, default=5,  help="Walk-forward windows")
    p.add_argument("--train-ratio", type=float, default=0.70, help="ML train fraction")
    p.add_argument("--slippage",    type=float, default=0.0005, help="Slippage per side")
    p.add_argument("--brokerage",   type=float, default=0.0003, help="Brokerage per trade")
    p.add_argument("--poll",        type=int,   default=60, help="Live poll interval (sec)")
    p.add_argument("--ml-model",    default=None, help="Path to saved MLFilter pickle")
    p.add_argument("--output",      default="logs/hybrid/backtest_trades.csv",
                   help="Output CSV for trade log")
    return p


def main() -> None:
    parser = _build_parser()
    args   = parser.parse_args()

    dispatch = {
        "backtest":   run_backtest,
        "live":       run_live,
        "optimize":   run_optimize,
        "scan":       run_scan,
        "importance": run_importance,
    }
    dispatch[args.mode](args)


if __name__ == "__main__":
    main()
