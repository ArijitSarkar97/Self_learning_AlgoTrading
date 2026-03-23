"""
Formats strategy signal dict into a rich terminal output.
"""

from __future__ import annotations

from datetime import datetime


def format_signal(result: dict) -> str:
    """
    Render a signal dict as a rich terminal report.
    Returns a formatted string ready for print().
    """
    if result.get("error") and not result.get("signal"):
        return f"\n[ERROR] {result['ticker']}: {result['error']}\n"

    ticker = result.get("ticker", "?")
    interval = result.get("interval", "?")
    signal = result.get("signal", "HOLD")
    confidence = result.get("confidence", 0.0) * 100
    entry = result.get("entry_price", 0.0)
    sl = result.get("stop_loss", 0.0)
    tp = result.get("take_profit", 0.0)
    sl_pct = result.get("sl_pct", 0.0)
    tp_pct = result.get("tp_pct", 0.0)
    rr = result.get("rr_ratio", 0.0)
    pos_size = result.get("position_size_pct", 0.0)
    win_rate = result.get("win_rate", 0.0) * 100
    versions = result.get("model_versions", {})
    rationale = result.get("rationale", {})
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    # Signal colour indicator (ASCII)
    signal_icon = "▲ BUY " if signal == "BUY" else "▼ SELL" if signal == "SELL" else "◆ HOLD"

    model_signals = rationale.get("model_signals", {})
    lstm_info = model_signals.get("lstm", {})
    rf_info = model_signals.get("rf", {})
    ppo_info = model_signals.get("ppo", {})

    override = rationale.get("override")
    override_line = f"\n  OVERRIDE:      {override}" if override else ""

    lines = [
        "",
        "═" * 62,
        f"  STRATEGY REPORT: {ticker:<12} | {interval:<4} | {now}",
        "═" * 62,
        f"  SIGNAL:         {signal_icon}  (Confidence: {confidence:.0f}%){override_line}",
        f"  ENTRY PRICE:    ₹{entry:,.2f}",
        f"  STOP LOSS:      ₹{sl:,.2f}  ({sl_pct:+.2f}%)  [2× ATR]",
        f"  TAKE PROFIT:    ₹{tp:,.2f}  ({tp_pct:+.2f}%)  [3× ATR]",
        f"  POSITION SIZE:  {pos_size:.1f}% of capital  (Kelly-adjusted)",
        f"  REWARD/RISK:    {rr:.2f}:1",
        "",
        "  MODEL CONSENSUS:",
        f"    LSTM:           {lstm_info.get('signal', '?'):<6} (prob: {lstm_info.get('prob', 0):.2f})",
        f"    RL Agent:       {ppo_info.get('signal', '?'):<6} (conf: {ppo_info.get('conf', 0):.2f})",
        f"    Random Forest:  {rf_info.get('signal', '?'):<6} (conf: {rf_info.get('conf', 0):.2f})",
        "",
        "  KEY INDICATORS:",
        f"    RSI(14):   {rationale.get('rsi_14', '?'):<8} {'[Overbought]' if (rationale.get('rsi_14') or 0) > 70 else '[Oversold]' if (rationale.get('rsi_14') or 50) < 30 else '[Neutral]'}",
        f"    MACD:      {rationale.get('macd', 0):+.4f}  [{rationale.get('macd_cross', '?')} crossover]",
        f"    VWAP:      ₹{rationale.get('vwap', 0):,.2f}  [Price {rationale.get('price_vs_vwap', '?')} VWAP]",
        f"    ATR(14):   ₹{rationale.get('atr_14', 0):.2f}",
        f"    BB:        Price at {rationale.get('bb_position', '?')} band",
        "",
        "  LIVE PERFORMANCE:",
        f"    Win Rate:   {win_rate:.0f}%  (from model registry)",
        "",
        f"  MODEL VERSIONS:  LSTM=v{versions.get('lstm','?')} | RF=v{versions.get('rf','?')} | PPO=v{versions.get('ppo','?')}",
        "═" * 62,
        "",
    ]
    return "\n".join(lines)


def format_signal_compact(result: dict) -> str:
    """One-line summary for use in watchlist tables."""
    ticker = result.get("ticker", "?")
    signal = result.get("signal", "HOLD")
    conf = result.get("confidence", 0.0) * 100
    entry = result.get("entry_price", 0.0)
    sl = result.get("stop_loss", 0.0)
    tp = result.get("take_profit", 0.0)
    icon = "▲" if signal == "BUY" else "▼" if signal == "SELL" else "◆"
    return (
        f"{icon} {ticker:<16} {signal:<5} {conf:5.0f}%  "
        f"Entry ₹{entry:>10,.2f}  SL ₹{sl:>10,.2f}  TP ₹{tp:>10,.2f}"
    )
