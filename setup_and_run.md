# Setup & Run Guide

## 1. Install dependencies

```bash
cd D:\Self_learning
pip install -r requirements.txt
```

> If TensorFlow fails on Python 3.13, try:
> `pip install tensorflow-cpu==2.18.0`

> `stable-baselines3` will pull PyTorch (~2GB disk). Ensure 5GB+ free.

---

## 2. First-time data fetch (for one stock)

```bash
cd D:\Self_learning
python -m data.features.pipeline RELIANCE.NS --interval 15m
```

This fetches 59 days of 15m NSE data into `db/market_data.db`.

---

## 3. Train all three models

```bash
python -m cli.main train RELIANCE.NS --full
```

For multiple stocks:
```bash
python -m cli.main train TCS.NS --full
python -m cli.main train INFY.NS --full
```

---

## 4. Get a strategy for any stock

```bash
python -m cli.main analyze RELIANCE.NS
python -m cli.main analyze TCS.NS --interval 5m
```

---

## 5. Backtest the strategy

```bash
python -m cli.main backtest RELIANCE.NS --days 30
python -m cli.main backtest INFY.NS --days 59
```

---

## 6. Scan all watchlist stocks at once

```bash
python -m cli.main watch scan
```

---

## 7. System status

```bash
python -m cli.main status
```

---

## 8. Start the continuous learning scheduler

```bash
python -m cli.main start-scheduler --run-now
```

This will:
- Immediately run a full data fetch + signal generation cycle
- Schedule daily data + signal jobs at 3:45 PM IST (Mon–Fri)
- Schedule weekly incremental retrain (Sunday 9 PM IST)
- Schedule monthly full retrain (1st Sunday of each month)

Keep this running in a terminal or set it up as a Windows Service / Task Scheduler.

---

## 9. Add more stocks

Edit `config/settings.py` → `WATCHLIST` list:
```python
WATCHLIST = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "WIPRO.NS",       # add more here
    "TATAMOTORS.NS",
]
```

---

## Project Structure

```
D:\Self_learning\
├── config/          → settings, logging
├── data/
│   ├── ingestion/   → fetcher (yfinance), validator
│   ├── storage/     → SQLite database wrapper
│   └── features/    → technical indicators, pipeline
├── models/
│   ├── lstm/        → LSTM price direction model
│   ├── rl/          → PPO reinforcement learning agent
│   └── ensemble/    → Random Forest classifier
├── strategy/        → signal voting, risk management, output formatting
├── backtesting_engine/ → walk-forward backtesting
├── learning/        → continuous loop, evaluator, model registry
├── performance/     → live signal tracking, metrics
├── cli/             → command-line interface
├── db/              → SQLite database file (auto-created)
├── saved_models/    → trained model checkpoints
└── logs/            → system logs
```

---

## How the continuous learning works

```
Every trading day (3:45 PM IST):
  1. Fetch today's 15m candles for all watchlist stocks
  2. Recompute technical indicators
  3. Generate BUY/SELL/HOLD signals for next session
  4. Check if prior open signals hit SL/TP → log WIN/LOSS

Every Sunday (9 PM IST):
  5. Incrementally retrain RF (30s) + LSTM (few minutes) + PPO RL
  6. Run 30-day walk-forward backtest for each model
  7. Compare new model vs champion (Sharpe, win rate, drawdown)
  8. Promote better model to champion automatically

Every 1st Sunday of month:
  9. Full retrain from scratch to prevent drift
```

---

## Strategy output explained

```
SIGNAL:         BUY / SELL / HOLD
CONFIDENCE:     How strongly 3 models agree (0–100%)
ENTRY PRICE:    Current bar's close price
STOP LOSS:      2× ATR below/above entry (volatility-adjusted)
TAKE PROFIT:    3× ATR above/below entry (1.5:1 minimum RR)
POSITION SIZE:  Kelly criterion % of your capital to deploy
```

> **Important:** This is a strategy recommendation system, not financial advice.
> Always apply your own judgment and risk management before trading.
