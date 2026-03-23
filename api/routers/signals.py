from __future__ import annotations
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from api.schemas.signal import SignalResponse, RationaleDetail, ModelVersions, ModelSignals, ModelSignalDetail, MethodRanking
import logging, json, pandas as pd

router = APIRouter()
logger = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=4)


class SignalMarker(BaseModel):
    time: int
    signal: str
    price: float
    confidence: float
    win_probability: Optional[float] = None
    stop_loss: Optional[float] = None
    target: Optional[float] = None
    trailing_sl: Optional[float] = None
    sl_pct: Optional[float] = None
    tp_pct: Optional[float] = None
    rr_ratio: Optional[float] = None
    atr: Optional[float] = None
    agreeing: Optional[int] = None
    total_active: Optional[int] = None
    strategies: Optional[List[str]] = None


class StrategyInfo(BaseModel):
    key: str
    name: str
    description: str
    win_rate: float
    total_return_pct: float
    profit_factor: float
    total_trades: int
    score: float
    max_drawdown_pct: Optional[float] = None
    weight: Optional[float] = None
    active: Optional[bool] = None


class OptimizedSignalResponse(BaseModel):
    best_strategy: Optional[StrategyInfo] = None
    all_strategies: List[StrategyInfo]
    active_strategies: Optional[List[str]] = None
    active_types: Optional[List[str]] = None
    ensemble_size: Optional[int] = None
    markers: List[SignalMarker]


def _run_signal(ticker: str, interval: str) -> dict:
    from data.storage.database import init_db
    from data.features.pipeline import run_pipeline
    from strategy.signal_generator import generate_signal
    init_db()
    run_pipeline(ticker, interval=interval, days=5)
    return generate_signal(ticker, interval=interval)


@router.get("/signal/{ticker}", response_model=SignalResponse)
async def get_signal(ticker: str, interval: str = Query("15m")):
    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(_executor, _run_signal, ticker, interval)

        rationale_raw = result.get("rationale", {})
        ms = rationale_raw.get("model_signals", {})

        return SignalResponse(
            signal_id=result.get("signal_id"),
            ticker=ticker,
            interval=interval,
            signal=result.get("signal", "HOLD"),
            confidence=float(result.get("confidence", 0)),
            entry_price=float(result.get("entry_price", 0)),
            stop_loss=result.get("stop_loss"),
            take_profit=result.get("take_profit"),
            sl_pct=result.get("sl_pct"),
            tp_pct=result.get("tp_pct"),
            rr_ratio=result.get("rr_ratio"),
            position_size_pct=result.get("position_size_pct"),
            model_versions=ModelVersions(**result.get("model_versions", {})) if result.get("model_versions") else None,
            rationale=RationaleDetail(
                rsi_14=rationale_raw.get("rsi_14"),
                macd=rationale_raw.get("macd"),
                macd_signal=rationale_raw.get("macd_signal"),
                macd_cross=rationale_raw.get("macd_cross"),
                vwap=rationale_raw.get("vwap"),
                atr_14=rationale_raw.get("atr_14"),
                bb_position=rationale_raw.get("bb_position"),
                price_vs_vwap=rationale_raw.get("price_vs_vwap"),
                override=rationale_raw.get("override"),
                model_signals=ModelSignals(
                    lstm=ModelSignalDetail(**ms["lstm"]) if ms.get("lstm") else None,
                    rf=ModelSignalDetail(**ms["rf"]) if ms.get("rf") else None,
                    ppo=ModelSignalDetail(**ms.get("ppo", {})) if ms.get("ppo") else None,
                ) if ms else None,
                signal_source=rationale_raw.get("signal_source"),
                ta_method_votes=rationale_raw.get("ta_method_votes"),
                recommended_method=rationale_raw.get("recommended_method"),
                recommended_method_name=rationale_raw.get("recommended_method_name"),
                recommended_reason=rationale_raw.get("recommended_reason"),
                method_rankings=[MethodRanking(**m) for m in rationale_raw.get("method_rankings", [])] if rationale_raw.get("method_rankings") else None,
            ),
            win_rate=result.get("win_rate"),
            error=result.get("error"),
        )
    except Exception as exc:
        logger.error("Signal generation failed for %s: %s", ticker, exc)
        raise HTTPException(status_code=500, detail=str(exc))


def _compute_optimized(ticker: str, interval: str, days: int = 30) -> dict:
    from data.storage.database import init_db, get_prices
    from strategy.optimizer import get_best_strategy_signals
    from datetime import datetime, timedelta
    init_db()

    # Normalize interval for DB lookup (try multiple aliases)
    interval_aliases = {
        "1h": ["1h", "60m"],
        "60m": ["60m", "1h"],
        "1w": ["1w", "1wk"],
        "1wk": ["1wk", "1w"],
    }
    aliases = interval_aliases.get(interval, [interval])

    # Load the requested interval data (for chart markers)
    df_chart = None
    for alias in aliases:
        df_chart = get_prices(ticker, alias)
        if not df_chart.empty:
            break
    if df_chart is None:
        df_chart = get_prices(ticker, interval)

    # For daily/weekly intervals, chart data IS the backtest data — no split needed.
    # For intraday intervals, use daily data for ranking (more history = better evaluation)
    # but generate markers from intraday data (correct timestamps for chart).
    is_long_tf = interval in ("1d", "D", "1w", "W", "1wk", "1M")

    if is_long_tf:
        # Daily/weekly: use ALL data for ranking, but trim for chart markers
        df_rank = df_chart
        if not df_chart.empty and "datetime" in df_chart.columns:
            cutoff = datetime.now() - timedelta(days=days)
            df_trimmed = df_chart[df_chart["datetime"] >= cutoff].reset_index(drop=True)
            chart_data = df_trimmed if len(df_trimmed) >= 60 else None
        else:
            chart_data = None
        logger.info("Using %s data (%d bars) for %s — ranking from all, markers trimmed to %d days",
                    interval, len(df_chart), ticker, days)
    else:
        # Intraday: use daily data for ranking, intraday for markers
        df_backtest = get_prices(ticker, "1d")
        if len(df_backtest) > len(df_chart) and len(df_backtest) >= 60:
            logger.info("Using daily data (%d bars) for %s strategy ranking, "
                        "chart markers from %s data (%d bars)",
                        len(df_backtest), ticker, interval, len(df_chart))
            df_rank = df_backtest
        else:
            df_rank = df_chart

        # Trim chart data to match the visible chart window (last N days)
        # so markers align with what the chart actually shows
        if not df_chart.empty and "datetime" in df_chart.columns:
            cutoff = datetime.now() - timedelta(days=days)
            df_chart_trimmed = df_chart[df_chart["datetime"] >= cutoff].reset_index(drop=True)
            logger.info("Trimming chart data: %d -> %d rows (cutoff=%s, days=%d)",
                        len(df_chart), len(df_chart_trimmed), cutoff, days)
            # Use trimmed data if it has enough bars, otherwise use all
            if len(df_chart_trimmed) >= 60:
                chart_data = df_chart_trimmed
            elif len(df_chart) >= 60:
                chart_data = df_chart
            else:
                chart_data = None
        else:
            chart_data = df_chart if len(df_chart) >= 60 else None

    if df_rank.empty or len(df_rank) < 60:
        return {"best_strategy": None, "all_strategies": [], "active_strategies": [],
                "active_types": [], "ensemble_size": 0, "markers": []}

    result = get_best_strategy_signals(df_rank, df_chart=chart_data, interval=interval)
    result.setdefault("active_strategies", [])
    result.setdefault("active_types", [])
    result.setdefault("ensemble_size", 0)

    # For daily/weekly intervals, normalize marker timestamps to midnight UTC
    # so they align with chart candle timestamps from the history endpoint
    if is_long_tf and result.get("markers"):
        from datetime import datetime as _dt, timezone as _tz
        for m in result["markers"]:
            ts = m["time"]
            d = _dt.fromtimestamp(ts, tz=_tz.utc).date()
            m["time"] = int(pd.Timestamp(d).timestamp())

    return result


class ExperimentStrategyResult(BaseModel):
    key: str
    name: str
    description: str
    win_rate: float
    total_return_pct: float
    profit_factor: float
    total_trades: int
    score: float
    max_drawdown_pct: Optional[float] = None
    markers: List[SignalMarker]


class ExperimentResponse(BaseModel):
    ticker: str
    interval: str
    strategies: List[ExperimentStrategyResult]


class StrategyListItem(BaseModel):
    key: str
    name: str
    description: str
    category: str


@router.get("/strategies", response_model=List[StrategyListItem])
async def list_strategies():
    """Return all available strategy definitions for the experiment UI."""
    from strategy.optimizer import STRATEGIES as ALL_STRATS

    def _categorize(key: str) -> str:
        if key.startswith("smc_"):
            return "Smart Money (SMC)"
        if key.startswith("sr_") or key.startswith("obv_") or key.startswith("vwap_") or key.startswith("vol_rsi") or key == "accum_dist":
            return "Support/Resistance + Volume"
        if key in ("golden_cross", "golden_cross_ema", "macd_weekly", "ema_alignment",
                   "elder_force", "elder_force_slow", "invest_combo"):
            return "Investment / Position"
        if key in ("supertrend_10_3", "supertrend_10_2", "supertrend_14_3",
                   "adx_14", "adx_20", "ichimoku_std", "ichimoku_fast",
                   "donchian_20", "donchian_55", "psar_std", "psar_slow",
                   "stoch_rsi_14", "stoch_rsi_21", "ema_ribbon",
                   "vol_breakout", "swing_combo"):
            return "Swing Trading"
        return "Intraday / Short-term"

    return [
        StrategyListItem(key=s.key, name=s.name, description=s.description,
                         category=_categorize(s.key))
        for s in ALL_STRATS
    ]


def _run_experiment(ticker: str, interval: str, strategy_keys: list[str]) -> dict:
    """Run specific strategies against a ticker and return per-strategy results."""
    from data.storage.database import init_db, get_prices
    from strategy.optimizer import STRATEGIES as ALL_STRATS, _backtest_strategy as _backtest, _score_strategy, SIGNAL_GENERATORS
    init_db()

    interval_aliases = {
        "1h": ["1h", "60m"], "60m": ["60m", "1h"],
        "1w": ["1w", "1wk"], "1wk": ["1wk", "1w"],
    }
    aliases = interval_aliases.get(interval, [interval])

    df_chart = None
    for alias in aliases:
        df_chart = get_prices(ticker, alias)
        if not df_chart.empty:
            break
    if df_chart is None:
        df_chart = get_prices(ticker, interval)

    is_long_tf = interval in ("1d", "D", "1w", "W", "1wk", "1M")

    if is_long_tf:
        df = df_chart
    else:
        df_daily = get_prices(ticker, "1d")
        df = df_daily if len(df_daily) > len(df_chart) and len(df_daily) >= 60 else df_chart

    if df.empty or len(df) < 60:
        return {"ticker": ticker, "interval": interval, "strategies": []}

    strat_map = {s.key: s for s in ALL_STRATS}
    results = []

    for key in strategy_keys:
        strat = strat_map.get(key)
        if not strat:
            continue
        gen_type = strat.params.get("type", "")
        gen_fn = SIGNAL_GENERATORS.get(gen_type)
        if not gen_fn:
            continue
        try:
            signals = gen_fn(df, strat.params)
            bt = _backtest(df, signals)
            # Generate markers from chart data
            marker_df = df_chart if not is_long_tf and len(df_chart) >= 60 else df
            chart_signals = gen_fn(marker_df, strat.params)

            markers = []
            for i in range(len(marker_df)):
                sig = chart_signals.iloc[i] if i < len(chart_signals) else ""
                if sig not in ("BUY", "SELL"):
                    continue
                row = marker_df.iloc[i]
                # Use 'datetime' column for timestamp
                dt_val = row.get("datetime", None)
                if dt_val is not None:
                    ts = int(pd.Timestamp(dt_val).timestamp())
                else:
                    ts = int(pd.Timestamp(marker_df.index[i]).timestamp())
                if ts <= 0:
                    continue
                markers.append({
                    "time": ts,
                    "signal": sig,
                    "price": float(row["close"]),
                    "confidence": float(bt.get("win_rate", 0.5)),
                })

            # Normalize timestamps for daily/weekly
            if is_long_tf:
                from datetime import datetime as _dt, timezone as _tz
                for m in markers:
                    d = _dt.fromtimestamp(m["time"], tz=_tz.utc).date()
                    m["time"] = int(pd.Timestamp(d).timestamp())

            results.append({
                "key": strat.key,
                "name": strat.name,
                "description": strat.description,
                "win_rate": bt.get("win_rate", 0),
                "total_return_pct": bt.get("total_return_pct", 0),
                "profit_factor": bt.get("profit_factor", 0),
                "total_trades": bt.get("total_trades", 0),
                "score": _score_strategy(bt, interval),
                "max_drawdown_pct": bt.get("max_drawdown_pct"),
                "markers": markers,
            })
        except Exception as e:
            logger.warning("Experiment strategy %s failed: %s", key, e)
            continue

    return {"ticker": ticker, "interval": interval, "strategies": results}


@router.get("/experiment/{ticker}", response_model=ExperimentResponse)
async def run_experiment(ticker: str, interval: str = Query("15m"),
                         strategies: str = Query(..., description="Comma-separated strategy keys")):
    """Run selected strategies against a ticker for comparison."""
    try:
        keys = [k.strip() for k in strategies.split(",") if k.strip()]
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(_executor, _run_experiment, ticker, interval, keys)
        return result
    except Exception as exc:
        logger.error("Experiment failed for %s: %s", ticker, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/signal-markers/{ticker}", response_model=OptimizedSignalResponse)
async def get_signal_markers(ticker: str, interval: str = Query("15m"), days: int = Query(30)):
    """
    Optimize strategies for this symbol, backtest each one against
    historical data, and return the best-performing strategy's signals
    as chart markers.
    """
    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(_executor, _compute_optimized, ticker, interval, days)
        return result
    except Exception as exc:
        logger.error("Signal markers failed for %s: %s", ticker, exc)
        raise HTTPException(status_code=500, detail=str(exc))
