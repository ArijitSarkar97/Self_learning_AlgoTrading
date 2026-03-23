"""Central configuration for the self-learning stock system."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "db" / "market_data.db"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
LOGS_DIR = BASE_DIR / "logs"

# Ensure directories exist
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# ── Market ────────────────────────────────────────────────────────────────────
# NSE equities use .NS suffix; BSE equities use .BO; MCX commodities use .MCX
WATCHLIST = [
    # ── NIFTY 50 ──────────────────────────────────────────────────────────────
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "BHARTIARTL.NS", "SBIN.NS", "LT.NS", "ITC.NS", "HINDUNILVR.NS",
    "BAJFINANCE.NS", "KOTAKBANK.NS", "AXISBANK.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "TATAMOTORS.NS", "WIPRO.NS", "HCLTECH.NS", "ADANIENT.NS",
    "ADANIPORTS.NS", "NTPC.NS", "POWERGRID.NS", "ONGC.NS", "ULTRACEMCO.NS",
    "NESTLEIND.NS", "JSWSTEEL.NS", "TATASTEEL.NS", "TECHM.NS", "ASIANPAINT.NS",
    "BAJAJFINSV.NS", "INDUSINDBK.NS", "COALINDIA.NS", "BPCL.NS", "GRASIM.NS",
    "CIPLA.NS", "DRREDDY.NS", "DIVISLAB.NS", "EICHERMOT.NS", "APOLLOHOSP.NS",
    "HEROMOTOCO.NS", "BRITANNIA.NS", "SHRIRAMFIN.NS", "TATACONSUM.NS", "M&M.NS",
    "HINDALCO.NS", "SBILIFE.NS", "HDFCLIFE.NS", "BAJAJ-AUTO.NS", "BEL.NS",
    "TRENT.NS",

    # ── NIFTY NEXT 50 / Popular F&O ───────────────────────────────────────────
    "BANKBARODA.NS", "PNB.NS", "CANBK.NS", "IDFCFIRSTB.NS", "FEDERALBNK.NS",
    "BANDHANBNK.NS", "AUBANK.NS", "LICHSGFIN.NS", "MANAPPURAM.NS", "MUTHOOTFIN.NS",
    "PEL.NS", "CHOLAFIN.NS", "SBICARD.NS", "RECLTD.NS", "PFC.NS",
    "IRCTC.NS", "IRFC.NS", "INDIANHOTELS.NS", "TATAPOWER.NS", "TORNTPHARM.NS",
    "LUPIN.NS", "AUROPHARMA.NS", "BIOCON.NS", "ALKEM.NS", "IPCALAB.NS",
    "PERSISTENT.NS", "LTIM.NS", "MPHASIS.NS", "COFORGE.NS", "NAUKRI.NS",
    "ZOMATO.NS", "PAYTM.NS", "DELHIVERY.NS", "POLICYBZR.NS",
    "HAL.NS", "BDL.NS", "BHEL.NS", "SAIL.NS", "NMDC.NS",
    "VEDL.NS", "NATIONALUM.NS", "JINDALSTEL.NS", "TATACOMM.NS",
    "GODREJCP.NS", "DABUR.NS", "MARICO.NS", "COLPAL.NS", "PIDILITIND.NS",
    "BERGEPAINT.NS", "HAVELLS.NS", "VOLTAS.NS", "CROMPTON.NS", "WHIRLPOOL.NS",
    "PAGEIND.NS", "TVSMOTOR.NS", "ASHOKLEY.NS", "BALKRISIND.NS", "MRF.NS",
    "MOTHERSON.NS", "BOSCHLTD.NS", "EXIDEIND.NS", "AMBUJACEM.NS", "ACC.NS",
    "SHREECEM.NS", "RAMCOCEM.NS", "DALBHARAT.NS",
    "SIEMENS.NS", "ABB.NS", "CUMMINSIND.NS", "THERMAX.NS",
    "DLF.NS", "GODREJPROP.NS", "OBEROIRLTY.NS", "PRESTIGE.NS", "PHOENIXLTD.NS",
    "INDHOTEL.NS", "JUBLFOOD.NS", "DEVYANI.NS",
    "CONCOR.NS", "GAIL.NS", "IOC.NS", "PETRONET.NS", "IGL.NS", "MGL.NS",
    "DEEPAKNTR.NS", "ATUL.NS", "PIIND.NS", "UPL.NS", "GNFC.NS",
    "LALPATHLAB.NS", "MAXHEALTH.NS", "FORTIS.NS", "METROPOLIS.NS",
    "MCDOWELL-N.NS", "UBL.NS", "TATAELXSI.NS", "LTTS.NS", "SONACOMS.NS",
    "IDEA.NS", "INDUSTOWER.NS", "LAURUSLABS.NS", "GMRINFRA.NS",
    "ABCAPITAL.NS", "CANFINHOME.NS", "AARTIIND.NS",
    "HINDPETRO.NS", "OFSS.NS", "NAVINFLUOR.NS", "ASTRAL.NS",
    "DIXON.NS", "POLYCAB.NS", "KEI.NS", "KAYNES.NS",
    "SYNGENE.NS", "GRANULES.NS", "NATCOPHARM.NS",
    "ICICIPRULI.NS", "ICICIGI.NS", "NIACL.NS", "STARHEALTH.NS",
    "MCX.NS", "BSE.NS", "CAMS.NS", "CDSL.NS",
    "TATACHEM.NS", "SRF.NS", "FLUOROCHEM.NS",
    "SUNDARMFIN.NS", "ABFRL.NS", "BATAINDIA.NS", "RELAXO.NS",
    "ESCORTS.NS", "BHARATFORG.NS", "APLAPOLLO.NS",
    "PVRINOX.NS", "LICI.NS", "JIOFIN.NS",
]

# MCX commodity watchlist (.MCX suffix = active front-month futures contract)
COMMODITY_WATCHLIST = [
    "CRUDEOIL.MCX",
    "GOLD.MCX",
    "SILVER.MCX",
    "NATURALGAS.MCX",
]

# Top 10 crypto (Yahoo Finance -USD suffix)
CRYPTO_WATCHLIST = [
    "BTC-USD",      # Bitcoin
    "ETH-USD",      # Ethereum
    "BNB-USD",      # Binance Coin
    "SOL-USD",      # Solana
    "XRP-USD",      # Ripple
    "ADA-USD",      # Cardano
    "DOGE-USD",     # Dogecoin
    "AVAX-USD",     # Avalanche
    "DOT-USD",      # Polkadot
    "MATIC-USD",    # Polygon
]

# MCX trading hours differ: 9:00 AM – 11:30 PM IST (for international commodities)
MCX_MARKET_OPEN_IST  = "09:00"
MCX_MARKET_CLOSE_IST = "23:30"

DEFAULT_INTERVAL = "15m"          # 5m or 15m for intraday
INTRADAY_INTERVALS = ["1m", "2m", "5m", "15m", "30m", "60m", "90m"]
MARKET_OPEN_IST = "09:15"
MARKET_CLOSE_IST = "15:30"

# yfinance intraday max lookback (60 days)
INTRADAY_LOOKBACK_DAYS = 59
# Daily lookback for model training
DAILY_LOOKBACK_DAYS = 365 * 2    # 2 years

# ── Model Hyperparameters ──────────────────────────────────────────────────────
LSTM_SEQUENCE_LEN = 60            # bars of history as LSTM input
LSTM_FORECAST_BARS = 3            # bars ahead to predict direction
RF_FORWARD_BARS = 3               # bars ahead for RF target
RF_BUY_THRESHOLD = 0.005          # +0.5% → BUY label
RF_SELL_THRESHOLD = -0.005        # -0.5% → SELL label

RL_INITIAL_TIMESTEPS = 200_000
RL_INCREMENTAL_TIMESTEPS = 50_000
RL_TRANSACTION_COST = 0.001       # 0.1% per trade
RL_STOP_LOSS_PCT = 0.30           # episode ends if portfolio drops 30%

# ── Risk Management ───────────────────────────────────────────────────────────
ATR_SL_MULTIPLIER = 2.0           # stop_loss = entry - ATR * multiplier
ATR_TP_MULTIPLIER = 3.0           # take_profit = entry + ATR * multiplier
KELLY_FRACTION = 0.5              # half-Kelly for position sizing

# ── Scheduler ─────────────────────────────────────────────────────────────────
SCHEDULER_TIMEZONE = "Asia/Kolkata"
# Daily job: 3:45 PM IST (after market close)
DAILY_JOB_HOUR = 15
DAILY_JOB_MINUTE = 45
# Weekly retrain: Sunday 9 PM IST
WEEKLY_RETRAIN_DAY = "sun"
WEEKLY_RETRAIN_HOUR = 21

# ── API Keys ──────────────────────────────────────────────────────────────────
ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY", "")

# Fyers API
FYERS_CLIENT_ID      = os.getenv("FYERS_CLIENT_ID", "")
FYERS_SECRET_KEY     = os.getenv("FYERS_SECRET_KEY", "")
FYERS_REDIRECT_URI   = os.getenv("FYERS_REDIRECT_URI",
                                  "https://trade.fyers.in/api-login/redirect-uri/index.html")
FYERS_ACCESS_TOKEN   = os.getenv("FYERS_ACCESS_TOKEN", "")

# Auto-order settings
FYERS_AUTO_ORDER_CONFIDENCE = float(os.getenv("FYERS_AUTO_ORDER_CONFIDENCE", "0.80"))
FYERS_CAPITAL_PER_TRADE     = float(os.getenv("FYERS_CAPITAL_PER_TRADE", "50000"))

# ── Champion promotion threshold ──────────────────────────────────────────────
CHAMPION_SHARPE_THRESHOLD = 0.95  # new model Sharpe >= champion * 0.95 to promote
MIN_WIN_RATE = 0.50
MAX_DRAWDOWN = 0.25
