"""
Hybrid Institutional-Grade Intraday Strategy
=============================================
Combines technical indicators + order-flow/volume signals + ML filter.

Modules
-------
data_loader      : OHLCV fetcher (yfinance historical / Fyers live)
feature_engine   : All technical indicators and derived features
strategy         : Signal logic (trend + momentum + volume + ATR)
ml_model         : RandomForest probability filter
backtester       : Vectorized walk-forward backtesting engine
risk_manager     : Position sizing, daily/drawdown limits
execution_engine : Live order management via Fyers
main             : CLI entry point

Quick start
-----------
Backtest::

    python -m strategy.hybrid.main --ticker RELIANCE.NS --mode backtest

Live::

    python -m strategy.hybrid.main --ticker RELIANCE.NS --mode live

Walk-forward optimization::

    python -m strategy.hybrid.main --ticker RELIANCE.NS --mode optimize
"""
from .strategy import HybridInstitutionalStrategy
from .feature_engine import FeatureEngine
from .ml_model import MLFilter
from .risk_manager import RiskManager
from .backtester import HybridBacktester

__all__ = [
    "HybridInstitutionalStrategy",
    "FeatureEngine",
    "MLFilter",
    "RiskManager",
    "HybridBacktester",
]
