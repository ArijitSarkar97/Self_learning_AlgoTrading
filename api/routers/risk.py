"""
Risk Dashboard — exposure analysis, drawdown tracking, position sizing, correlation.
"""
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from config.logging_config import get_logger
from config.settings import WATCHLIST

logger = get_logger(__name__)
router = APIRouter(tags=["risk"])

@router.get("/risk/overview")
async def risk_overview():
    """Get comprehensive risk overview."""
    import json, os
    # Load paper trades for exposure analysis
    paper_file = os.path.join(os.path.dirname(__file__), "..", "..", "db", "paper_trades.json")
    positions = []
    if os.path.exists(paper_file):
        with open(paper_file) as f:
            data = json.load(f)
            positions = data.get("positions", [])

    # Calculate exposure
    total_exposure = sum(p["entry_price"] * p["quantity"] for p in positions if p.get("status") == "OPEN")

    # Sector mapping (simplified for NSE stocks)
    sector_map = {
        "RELIANCE": "Energy", "ONGC": "Energy", "IOC": "Energy", "BPCL": "Energy", "GAIL": "Energy",
        "TCS": "IT", "INFY": "IT", "WIPRO": "IT", "HCLTECH": "IT", "TECHM": "IT", "LTI": "IT",
        "HDFCBANK": "Banking", "ICICIBANK": "Banking", "SBIN": "Banking", "KOTAKBANK": "Banking", "AXISBANK": "Banking", "INDUSINDBK": "Banking", "BANKBARODA": "Banking", "PNB": "Banking",
        "HINDUNILVR": "FMCG", "ITC": "FMCG", "NESTLEIND": "FMCG", "BRITANNIA": "FMCG", "DABUR": "FMCG",
        "SUNPHARMA": "Pharma", "DRREDDY": "Pharma", "CIPLA": "Pharma", "DIVISLAB": "Pharma",
        "MARUTI": "Auto", "TATAMOTORS": "Auto", "M&M": "Auto", "BAJAJ-AUTO": "Auto", "HEROMOTOCO": "Auto",
        "TATASTEEL": "Metals", "JSWSTEEL": "Metals", "HINDALCO": "Metals", "COALINDIA": "Metals",
        "LT": "Infra", "ULTRACEMCO": "Infra", "ADANIPORTS": "Infra", "GRASIM": "Infra",
        "BAJFINANCE": "Finance", "BAJAJFINSV": "Finance", "HDFC": "Finance",
        "BHARTIARTL": "Telecom", "POWERGRID": "Power", "NTPC": "Power",
        "TITAN": "Consumer", "ASIANPAINT": "Consumer", "PIDILITIND": "Consumer",
    }

    # Sector exposure
    sector_exposure = {}
    for p in positions:
        if p.get("status") != "OPEN":
            continue
        ticker_clean = p["ticker"].replace(".NS", "").replace("NSE:", "")
        sector = sector_map.get(ticker_clean, "Other")
        exposure = p["entry_price"] * p["quantity"]
        sector_exposure[sector] = sector_exposure.get(sector, 0) + exposure

    # Daily loss limit check
    daily_loss_limit = 50000  # Rs 50k default
    realized_today = sum(p.get("pnl", 0) for p in positions if p.get("status") in ("WIN", "LOSS"))
    unrealized = sum(p.get("pnl", 0) for p in positions if p.get("status") == "OPEN")

    # Position sizing recommendations
    recs = []
    for p in positions:
        if p.get("status") != "OPEN":
            continue
        risk_per_share = abs(p["entry_price"] - p.get("sl", p["entry_price"] * 0.98))
        risk_total = risk_per_share * p["quantity"]
        recs.append({
            "ticker": p["ticker"],
            "quantity": p["quantity"],
            "risk_per_share": round(risk_per_share, 2),
            "total_risk": round(risk_total, 2),
            "risk_pct": round(risk_total / 1000000 * 100, 2),  # % of 10L capital
        })

    return {
        "total_exposure": round(total_exposure, 2),
        "open_positions": len([p for p in positions if p.get("status") == "OPEN"]),
        "sector_exposure": sector_exposure,
        "daily_loss_limit": daily_loss_limit,
        "realized_today": round(realized_today, 2),
        "unrealized_pnl": round(unrealized, 2),
        "daily_pnl": round(realized_today + unrealized, 2),
        "loss_limit_used_pct": round(abs(min(0, realized_today + unrealized)) / daily_loss_limit * 100, 2),
        "position_risks": recs,
    }

@router.get("/risk/correlation")
async def risk_correlation():
    """Get correlation matrix for watchlist stocks."""
    from data.ingestion.fetcher import fetch_yfinance

    tickers = WATCHLIST[:20]  # Top 20 for performance
    close_data = {}

    for ticker in tickers:
        try:
            df = fetch_yfinance(ticker, interval="1d", days=60)
            if not df.empty and "close" in df.columns:
                close_data[ticker.replace(".NS", "")] = df["close"].values[-30:]
        except Exception:
            continue

    if len(close_data) < 3:
        return {"matrix": [], "tickers": []}

    # Align lengths
    min_len = min(len(v) for v in close_data.values())
    aligned = {k: v[-min_len:] for k, v in close_data.items()}

    df_prices = pd.DataFrame(aligned)
    returns = df_prices.pct_change().dropna()

    if returns.empty:
        return {"matrix": [], "tickers": []}

    corr = returns.corr()
    tickers_list = list(corr.columns)
    matrix = corr.values.tolist()

    # Round values
    matrix = [[round(v, 3) for v in row] for row in matrix]

    return {
        "tickers": tickers_list,
        "matrix": matrix,
    }

@router.get("/risk/var")
async def value_at_risk():
    """Calculate Value at Risk for current positions."""
    import json, os
    paper_file = os.path.join(os.path.dirname(__file__), "..", "..", "db", "paper_trades.json")
    positions = []
    if os.path.exists(paper_file):
        with open(paper_file) as f:
            data = json.load(f)
            positions = [p for p in data.get("positions", []) if p.get("status") == "OPEN"]

    if not positions:
        return {"var_95": 0, "var_99": 0, "expected_shortfall": 0, "positions": []}

    from data.ingestion.fetcher import fetch_yfinance

    position_vars = []
    total_var_95 = 0

    for p in positions:
        try:
            df = fetch_yfinance(p["ticker"], interval="1d", days=30)
            if df.empty:
                continue
            returns = df["close"].pct_change().dropna().values
            if len(returns) < 5:
                continue

            exposure = p["entry_price"] * p["quantity"]
            var_95 = float(np.percentile(returns, 5)) * exposure
            var_99 = float(np.percentile(returns, 1)) * exposure

            position_vars.append({
                "ticker": p["ticker"],
                "exposure": round(exposure, 2),
                "var_95": round(abs(var_95), 2),
                "var_99": round(abs(var_99), 2),
                "daily_vol": round(float(np.std(returns)) * 100, 2),
            })
            total_var_95 += abs(var_95)
        except Exception:
            continue

    return {
        "var_95": round(total_var_95, 2),
        "var_99": round(total_var_95 * 1.3, 2),  # approximate
        "positions": position_vars,
    }
