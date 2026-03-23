"""
Compare Trailing Stop Loss vs Fixed SL/TP backtest performance.
Tests across multiple tickers and strategies to see which approach is more profitable.
"""
import sys, os

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from data.storage.database import init_db, get_prices
from strategy.optimizer import (
    optimize_strategies, SIGNAL_GENERATORS, _compute_atr
)

init_db()


def backtest_fixed_sl_tp(df, signals, atr, sl_mult=1.5, tp_mult=2.5):
    """Exit at fixed SL or fixed TP only."""
    trades = []
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    position = None

    for i in range(len(df)):
        sig = signals.iloc[i]
        price = close[i]
        atr_val = atr.iloc[i] if i < len(atr) and not np.isnan(atr.iloc[i]) else 0

        if position is None:
            if sig in ("BUY", "SELL") and atr_val > 0:
                if sig == "BUY":
                    sl = price - atr_val * sl_mult
                    tp = price + atr_val * tp_mult
                else:
                    sl = price + atr_val * sl_mult
                    tp = price - atr_val * tp_mult
                position = {"type": sig, "entry": price, "sl": sl, "tp": tp}
        else:
            if position["type"] == "BUY":
                if low[i] <= position["sl"]:
                    ret = (position["sl"] - position["entry"]) / position["entry"] * 100
                    trades.append(ret)
                    position = None
                elif high[i] >= position["tp"]:
                    ret = (position["tp"] - position["entry"]) / position["entry"] * 100
                    trades.append(ret)
                    position = None
                elif sig == "SELL":
                    ret = (price - position["entry"]) / position["entry"] * 100
                    trades.append(ret)
                    position = None
            else:
                if high[i] >= position["sl"]:
                    ret = (position["entry"] - position["sl"]) / position["entry"] * 100
                    trades.append(ret)
                    position = None
                elif low[i] <= position["tp"]:
                    ret = (position["entry"] - position["tp"]) / position["entry"] * 100
                    trades.append(ret)
                    position = None
                elif sig == "BUY":
                    ret = (position["entry"] - price) / position["entry"] * 100
                    trades.append(ret)
                    position = None

    if position and len(close) > 0:
        if position["type"] == "BUY":
            trades.append((close[-1] - position["entry"]) / position["entry"] * 100)
        else:
            trades.append((position["entry"] - close[-1]) / position["entry"] * 100)

    return trades


def backtest_trailing_sl(df, signals, atr, sl_mult=1.5, tp_mult=2.5):
    """Exit at trailing SL or TP. Trailing SL follows price."""
    trades = []
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    position = None

    for i in range(len(df)):
        sig = signals.iloc[i]
        price = close[i]
        atr_val = atr.iloc[i] if i < len(atr) and not np.isnan(atr.iloc[i]) else 0

        if position is None:
            if sig in ("BUY", "SELL") and atr_val > 0:
                if sig == "BUY":
                    sl = price - atr_val * sl_mult
                    tp = price + atr_val * tp_mult
                else:
                    sl = price + atr_val * sl_mult
                    tp = price - atr_val * tp_mult
                position = {"type": sig, "entry": price, "sl": sl, "tp": tp, "trail": sl}
        else:
            # Update trailing SL
            if atr_val > 0:
                if position["type"] == "BUY":
                    new_trail = high[i] - atr_val * sl_mult
                    position["trail"] = max(position["trail"], new_trail)
                else:
                    new_trail = low[i] + atr_val * sl_mult
                    position["trail"] = min(position["trail"], new_trail)

            if position["type"] == "BUY":
                if low[i] <= position["trail"]:
                    exit_price = position["trail"]
                    ret = (exit_price - position["entry"]) / position["entry"] * 100
                    trades.append(ret)
                    position = None
                elif high[i] >= position["tp"]:
                    ret = (position["tp"] - position["entry"]) / position["entry"] * 100
                    trades.append(ret)
                    position = None
                elif sig == "SELL":
                    ret = (price - position["entry"]) / position["entry"] * 100
                    trades.append(ret)
                    position = None
            else:
                if high[i] >= position["trail"]:
                    exit_price = position["trail"]
                    ret = (position["entry"] - exit_price) / position["entry"] * 100
                    trades.append(ret)
                    position = None
                elif low[i] <= position["tp"]:
                    ret = (position["entry"] - position["tp"]) / position["entry"] * 100
                    trades.append(ret)
                    position = None
                elif sig == "BUY":
                    ret = (position["entry"] - price) / position["entry"] * 100
                    trades.append(ret)
                    position = None

    if position and len(close) > 0:
        if position["type"] == "BUY":
            trades.append((close[-1] - position["entry"]) / position["entry"] * 100)
        else:
            trades.append((position["entry"] - close[-1]) / position["entry"] * 100)

    return trades


def summarize(trades):
    if not trades:
        return {"n": 0, "wr": 0, "total": 0, "avg": 0, "pf": 0, "avg_win": 0, "avg_loss": 0}
    wins = [t for t in trades if t > 0]
    losses = [t for t in trades if t <= 0]
    gross_profit = sum(wins) if wins else 0
    gross_loss = abs(sum(losses)) if losses else 0.001
    return {
        "n": len(trades),
        "wr": len(wins) / len(trades) * 100,
        "total": sum(trades),
        "avg": np.mean(trades),
        "pf": gross_profit / gross_loss,
        "avg_win": np.mean(wins) if wins else 0,
        "avg_loss": np.mean(losses) if losses else 0,
    }


def print_row(label, s):
    print(f"    {label}: {s['n']:3d} trades | WR {s['wr']:5.1f}% | Total {s['total']:+8.2f}% | "
          f"Avg {s['avg']:+6.3f}% | PF {s['pf']:5.2f} | AvgWin {s['avg_win']:+6.3f}% | AvgLoss {s['avg_loss']:+6.3f}%")


# ══════════════════════════════════════════════════════════════════
print("=" * 110)
print("  TRAILING STOP LOSS vs FIXED SL/TP — PERFORMANCE COMPARISON")
print("  Using 5 years daily data, ATR(14), SL=1.5x ATR, TP=2.5x ATR")
print("=" * 110)

grand_fixed = []
grand_trail = []

for ticker in ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS"]:
    df = get_prices(ticker, "1d")
    if df.empty or len(df) < 100:
        print(f"\n  {ticker}: insufficient data, skipping")
        continue
    df = df.sort_values("datetime").reset_index(drop=True)
    atr = _compute_atr(df, 14)

    ranked = optimize_strategies(df)
    if not ranked:
        continue

    active = [s for s in ranked if s["score"] > 0 and s["total_trades"] >= 3][:5]

    print(f"\n{'=' * 110}")
    print(f"  {ticker} -- {len(df)} daily bars -- Top {len(active)} strategies")
    print(f"{'=' * 110}")

    ticker_fixed = []
    ticker_trail = []

    for strat in active[:3]:
        gen_fn = SIGNAL_GENERATORS.get(strat["params"]["type"])
        if not gen_fn:
            continue
        signals = gen_fn(df, strat["params"])

        fixed = backtest_fixed_sl_tp(df, signals, atr)
        trail = backtest_trailing_sl(df, signals, atr)

        ticker_fixed.extend(fixed)
        ticker_trail.extend(trail)

        sf = summarize(fixed)
        st = summarize(trail)

        print(f"\n  {strat['name']} ({strat['key']})")
        print_row("FIXED    ", sf)
        print_row("TRAILING ", st)

        diff = st["total"] - sf["total"]
        winner = "TRAILING WINS" if diff > 0 else "FIXED WINS"
        print(f"    --> Difference: {diff:+.2f}%  ({winner})")

    if ticker_fixed and ticker_trail:
        sf = summarize(ticker_fixed)
        st = summarize(ticker_trail)
        print(f"\n  --- {ticker} OVERALL ---")
        print_row("FIXED    ", sf)
        print_row("TRAILING ", st)
        diff = st["total"] - sf["total"]
        print(f"    --> NET: {diff:+.2f}%  ({'TRAILING BETTER' if diff > 0 else 'FIXED BETTER'})")

    grand_fixed.extend(ticker_fixed)
    grand_trail.extend(ticker_trail)

# Grand total
print(f"\n{'=' * 110}")
print("  GRAND TOTAL ACROSS ALL TICKERS")
print(f"{'=' * 110}")
sf = summarize(grand_fixed)
st = summarize(grand_trail)
print_row("FIXED    ", sf)
print_row("TRAILING ", st)
diff = st["total"] - sf["total"]
print(f"    --> GRAND NET: {diff:+.2f}%  ({'TRAILING BETTER' if diff > 0 else 'FIXED BETTER'})")
print(f"\n    Win Rate improvement: {st['wr'] - sf['wr']:+.1f}%")
print(f"    Profit Factor improvement: {st['pf'] - sf['pf']:+.2f}")
print(f"    Avg trade improvement: {st['avg'] - sf['avg']:+.3f}%")
print(f"    Avg Win change: {st['avg_win'] - sf['avg_win']:+.3f}%")
print(f"    Avg Loss change: {st['avg_loss'] - sf['avg_loss']:+.3f}%")
print("=" * 110)
