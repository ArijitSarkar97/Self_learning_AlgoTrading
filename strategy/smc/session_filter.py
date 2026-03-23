"""
Session Filter — Trade Only During Active Market Hours

Filters signals to only fire during high-liquidity trading sessions:
- Indian Stocks (NSE): 9:15-11:30 AM and 1:30-3:15 PM IST
- MCX Crude Oil: 6:30-11:30 PM IST
- Avoids low-liquidity lunch hours and pre/post market
"""

from __future__ import annotations
import pandas as pd
import numpy as np


def is_active_session(dt: pd.Timestamp, ticker: str = "") -> bool:
    """Check if the given timestamp is in an active trading session."""
    # Convert to IST if needed
    hour = dt.hour
    minute = dt.minute
    time_val = hour * 60 + minute  # Minutes since midnight

    is_mcx = any(x in ticker.upper() for x in ["MCX", "CRUDEOIL", "GOLD", "SILVER", "NATURALGAS"])

    if is_mcx:
        # MCX evening session: 6:30 PM - 11:30 PM IST (18:30 - 23:30)
        return 18 * 60 + 30 <= time_val <= 23 * 60 + 30
    else:
        # NSE morning session: 9:15 AM - 11:30 AM (9:15 - 11:30)
        morning = 9 * 60 + 15 <= time_val <= 11 * 60 + 30
        # NSE afternoon session: 1:30 PM - 3:15 PM (13:30 - 15:15)
        afternoon = 13 * 60 + 30 <= time_val <= 15 * 60 + 15
        return morning or afternoon


def apply_session_filter(df: pd.DataFrame, ticker: str = "") -> pd.Series:
    """
    Returns a boolean Series indicating which bars are in active sessions.

    For daily/weekly data, all bars are considered active.
    For intraday data, only bars during active sessions pass.
    """
    if "datetime" not in df.columns:
        return pd.Series(True, index=df.index)

    dt_col = pd.to_datetime(df["datetime"])

    # Check if data is intraday (has time variation within a day)
    if len(dt_col) < 2:
        return pd.Series(True, index=df.index)

    # If all times are midnight, this is daily data — all active
    times = dt_col.dt.time
    unique_times = times.nunique()
    if unique_times <= 2:
        return pd.Series(True, index=df.index)

    # Intraday — apply session filter
    return pd.Series(
        [is_active_session(t, ticker) for t in dt_col],
        index=df.index
    )
