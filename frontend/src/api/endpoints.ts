import { api } from './client'
import type {
  WatchlistItem, SignalResponse, HistoryBar,
  BacktestResponse, PortfolioResponse, ModelInfo, ScannerRow,
} from '../types'

export const fetchWatchlist = () =>
  api.get<WatchlistItem[]>('/watchlist').then((r) =>
    r.data.map((item) => ({
      ...item,
      signal: item.latest_signal?.signal,
      confidence: item.latest_signal?.confidence ?? 0,
      entry_price: item.latest_signal?.entry_price ?? item.live_price ?? 0,
      stop_loss: item.latest_signal?.stop_loss ?? undefined,
      take_profit: item.latest_signal?.take_profit ?? undefined,
    }))
  )

export const fetchSignal = (ticker: string, interval = '15m') =>
  api.get<SignalResponse>(`/signal/${ticker}`, { params: { interval } }).then((r) => r.data)

export const fetchHistory = (ticker: string, interval = '15m', days = 30) =>
  api.get<HistoryBar[]>(`/history/${ticker}`, { params: { interval, days } }).then((r) => r.data)

export interface SignalMarker {
  time: number
  signal: 'BUY' | 'SELL'
  price: number
  confidence: number
  win_probability?: number
  stop_loss?: number
  target?: number
  trailing_sl?: number
  sl_pct?: number
  tp_pct?: number
  rr_ratio?: number
  atr?: number
  agreeing?: number
  total_active?: number
  strategies?: string[]
}

export interface StrategyInfo {
  key: string
  name: string
  description: string
  win_rate: number
  total_return_pct: number
  profit_factor: number
  total_trades: number
  score: number
  max_drawdown_pct?: number
  weight?: number
  active?: boolean
}

export interface OptimizedSignalResponse {
  best_strategy: StrategyInfo | null
  all_strategies: StrategyInfo[]
  active_strategies?: string[]
  active_types?: string[]
  ensemble_size?: number
  markers: SignalMarker[]
}

export const fetchSignalMarkers = (ticker: string, interval = '15m', days = 30) =>
  api.get<OptimizedSignalResponse>(`/signal-markers/${ticker}`, { params: { interval, days } }).then((r) => r.data)

export const fetchPortfolio = () =>
  api.get<PortfolioResponse>('/portfolio').then((r) => r.data)

export const fetchModels = (ticker: string) =>
  api.get<ModelInfo[]>(`/models/${ticker}`).then((r) => r.data)

export const triggerTrain = (ticker: string, full = false) =>
  api.post<{ task_id: string; message: string }>(`/train/${ticker}`, null, {
    params: { full },
  }).then((r) => r.data)

// Experiment endpoints
export interface StrategyListItem {
  key: string
  name: string
  description: string
  category: string
}

export interface ExperimentStrategyResult {
  key: string
  name: string
  description: string
  win_rate: number
  total_return_pct: number
  profit_factor: number
  total_trades: number
  score: number
  max_drawdown_pct?: number
  markers: SignalMarker[]
}

export interface ExperimentResponse {
  ticker: string
  interval: string
  strategies: ExperimentStrategyResult[]
}

export const fetchStrategies = () =>
  api.get<StrategyListItem[]>('/strategies').then((r) => r.data)

export const runExperiment = (ticker: string, interval: string, strategies: string[]) =>
  api.get<ExperimentResponse>(`/experiment/${ticker}`, {
    params: { interval, strategies: strategies.join(',') },
  }).then((r) => r.data)

export const fetchTrainStatus = (taskId: string) =>
  api.get<{ task_id: string; status: string; result?: unknown }>(`/train/status/${taskId}`).then((r) => r.data)

export const runBacktest = (ticker: string, interval = '15m', days = 30) =>
  api.post<BacktestResponse>(`/backtest/${ticker}`, null, {
    params: { interval, days },
  }).then((r) => r.data)

export const fetchScanner = (interval = '15m') =>
  api.get<ScannerRow[]>('/scanner', { params: { interval } }).then((r) => r.data)

export const fetchTickers = () =>
  api.get<string[]>('/tickers').then((r) => r.data)

// ── HFT endpoints ──────────────────────────────────────────────────────

export interface HFTStats {
  total_ticks: number
  parse_errors: number
  out_of_order: number
  symbols: number
  buffer_sizes: Record<string, number>
  order_book_symbols: number
  order_flow_symbols: number
  feature_symbols: number
  total_signals: number
  storage_written: number
  storage_buffered: number
  is_live: boolean
}

export interface HFTSignalItem {
  symbol: string
  timestamp: number
  side: 'BUY' | 'SELL'
  confidence: number
  reason: string
  signal_type: string
  mid_price: number
  spread_bps: number
  imbalance: number
  net_delta: number
  trade_intensity: number
  price_velocity: number
}

export interface HFTSymbolSummary {
  symbol: string
  ltp: number
  mid_price: number
  spread_bps: number
  imbalance: number
  net_delta: number
  cumulative_delta: number
  trade_intensity: number
  price_velocity: number
  volume_spike: number
  tick_count: number
  signal_count: number
  last_signal: HFTSignalItem | null
}

export interface OrderBookLevel {
  price: number
  quantity: number
  orders: number
}

export interface OrderBookData {
  symbol: string
  mid_price: number
  spread: number
  spread_bps: number
  imbalance: number
  weighted_mid: number
  bid_depth: number
  ask_depth: number
  best_bid: number
  best_ask: number
  best_bid_qty: number
  best_ask_qty: number
  levels: number
  bids: OrderBookLevel[]
  asks: OrderBookLevel[]
}

export interface OrderFlowData {
  symbol: string
  buy_volume: number
  sell_volume: number
  net_delta: number
  cumulative_delta: number
  trade_count: number
  trades_per_second: number
  avg_trade_size: number
  aggressive_buy_ratio: number
  aggressive_sell_ratio: number
  aggression_imbalance: number
  vwap: number
  price_impact_bps: number
}

export interface MicroFeatures {
  symbol: string
  timestamp: number
  spread_bps: number
  spread_z_score: number
  imbalance_l1: number
  imbalance_l3: number
  imbalance_l5: number
  weighted_imbalance: number
  bid_depth: number
  ask_depth: number
  depth_ratio: number
  liquidity_score: number
  mid_price: number
  price_velocity: number
  price_volatility: number
  trade_intensity: number
  net_delta: number
  cumulative_delta: number
  vwap_deviation_bps: number
  volume_spike: number
  ema_imbalance: number
  ema_spread: number
  ema_intensity: number
}

export interface SimulateResult {
  ticks_processed: number
  symbol: string
  signals: Array<{
    side: string
    confidence: number
    type: string
    reason: string
    price: number
  }>
  stats: Record<string, unknown>
}

export const fetchHFTStats = () =>
  api.get<HFTStats>('/hft/stats').then((r) => r.data)

export const fetchHFTSymbols = () =>
  api.get<HFTSymbolSummary[]>('/hft/symbols').then((r) => r.data)

export const fetchHFTOrderBook = (symbol: string) =>
  api.get<OrderBookData>(`/hft/orderbook/${symbol}`).then((r) => r.data)

export const fetchHFTFlow = (symbol: string) =>
  api.get<OrderFlowData>(`/hft/flow/${symbol}`).then((r) => r.data)

export const fetchHFTFeatures = (symbol: string) =>
  api.get<MicroFeatures>(`/hft/features/${symbol}`).then((r) => r.data)

export const fetchHFTSignals = (symbol?: string, limit = 50) =>
  api.get<HFTSignalItem[]>('/hft/signals', {
    params: { symbol, limit },
  }).then((r) => r.data)

export const fetchHFTConfig = () =>
  api.get<Record<string, unknown>>('/hft/config').then((r) => r.data)

export const simulateHFT = (symbol: string, ticks = 200, trend = 0.1, basePrice = 2450) =>
  api.post<SimulateResult>('/hft/simulate', null, {
    params: { symbol, ticks, trend, base_price: basePrice },
  }).then((r) => r.data)

// ── Paper Trading endpoints ─────────────────────────────────────────────

export interface PaperPositionData {
  ticker: string
  side: string
  entry_price: number
  current_price: number
  quantity: number
  sl: number
  tp: number
  trailing_sl: number
  entry_time: string
  pnl: number
  pnl_pct: number
  status: string
  confidence?: number
}

export interface EquityCurvePoint {
  time: string
  equity: number
}

export interface PaperPortfolioData {
  capital: number
  available: number
  positions: PaperPositionData[]
  closed_trades: PaperPositionData[]
  total_pnl: number
  win_rate: number
  total_trades: number
  wins: number
  losses: number
  sharpe_ratio: number
  max_drawdown_pct: number
  is_active: boolean
  equity_curve: EquityCurvePoint[]
}

export const fetchPaperPortfolio = () =>
  api.get<PaperPortfolioData>('/paper/portfolio').then((r) => r.data)

export const togglePaperTrading = () =>
  api.post<{ is_active: boolean }>('/paper/toggle').then((r) => r.data)

export const resetPaperPortfolio = (capital = 1000000) =>
  api.post<{ status: string; capital: number }>('/paper/reset', null, { params: { capital } }).then((r) => r.data)

export const executePaperSignal = (params: {
  ticker: string
  signal: string
  entry_price: number
  sl: number
  tp: number
  confidence?: number
}) =>
  api.post('/paper/execute-signal', null, { params }).then((r) => r.data)

export const updatePaperPrices = () =>
  api.post('/paper/update-prices').then((r) => r.data)

export const closePaperPosition = (ticker: string) =>
  api.post(`/paper/close/${ticker}`).then((r) => r.data)

export const autoScanAndTrade = (market = 'crypto', interval = '15m', capitalPerTrade = 50000, minConfidence = 0.6) =>
  api.post('/paper/auto-scan', null, {
    params: { market, interval, capital_per_trade: capitalPerTrade, min_confidence: minConfidence },
  }).then((r) => r.data)

export const updateCryptoPrices = () =>
  api.post('/paper/update-crypto-prices').then((r) => r.data)

// ── Alerts endpoints ────────────────────────────────────────────────────

export interface AlertsConfig {
  telegram_bot_token: string
  telegram_chat_id: string
  enabled: boolean
  min_confidence: number
  alert_on_buy: boolean
  alert_on_sell: boolean
  alert_history: AlertHistoryItem[]
}

export interface AlertHistoryItem {
  ticker: string
  signal: string
  confidence: number
  entry: number
  time: string
  sent: boolean
}

export const fetchAlertsConfig = () =>
  api.get<AlertsConfig>('/alerts/config').then((r) => r.data)

export const updateAlertsConfig = (params: Partial<AlertsConfig>) =>
  api.post('/alerts/config', null, { params }).then((r) => r.data)

export const testTelegram = () =>
  api.post<{ success: boolean }>('/alerts/test').then((r) => r.data)

export const fetchAlertHistory = (limit = 50) =>
  api.get<{ alerts: AlertHistoryItem[] }>('/alerts/history', { params: { limit } }).then((r) => r.data)

// ── Strategy Leaderboard endpoints ──────────────────────────────────────

export interface LeaderboardEntry {
  strategy: string
  total_signals: number
  wins: number
  losses: number
  pending: number
  win_rate: number
  total_pnl: number
  avg_confidence: number
  score: number
}

export const fetchLeaderboard = () =>
  api.get<{ leaderboard: LeaderboardEntry[] }>('/strategies/leaderboard').then((r) => r.data)

export const fetchStrategyWeights = () =>
  api.get<{ weights: Record<string, number> }>('/strategies/weights').then((r) => r.data)

export const resolveStrategies = () =>
  api.post('/strategies/resolve').then((r) => r.data)

export const fetchStrategyDetail = (name: string) =>
  api.get(`/strategies/detail/${name}`).then((r) => r.data)

// ── Risk endpoints ──────────────────────────────────────────────────────

export interface RiskOverview {
  total_exposure: number
  open_positions: number
  sector_exposure: Record<string, number>
  daily_loss_limit: number
  realized_today: number
  unrealized_pnl: number
  daily_pnl: number
  loss_limit_used_pct: number
  position_risks: Array<{
    ticker: string
    quantity: number
    risk_per_share: number
    total_risk: number
    risk_pct: number
  }>
}

export interface CorrelationData {
  tickers: string[]
  matrix: number[][]
}

export interface VaRData {
  var_95: number
  var_99: number
  positions: Array<{
    ticker: string
    exposure: number
    var_95: number
    var_99: number
    daily_vol: number
  }>
}

export const fetchRiskOverview = () =>
  api.get<RiskOverview>('/risk/overview').then((r) => r.data)

export const fetchRiskCorrelation = () =>
  api.get<CorrelationData>('/risk/correlation').then((r) => r.data)

export const fetchVaR = () =>
  api.get<VaRData>('/risk/var').then((r) => r.data)

// ── Confluence endpoints ────────────────────────────────────────────────

export interface ConfluenceResult {
  ticker: string
  timeframes: Record<string, { signal: string; strength: number }>
  confluence_score: number
  confluence_level: string
  confluence_pct: number
  direction_counts: Record<string, number>
}

export const fetchConfluence = (ticker: string) =>
  api.get<ConfluenceResult>(`/confluence/${ticker}`).then((r) => r.data)

export const scanConfluence = () =>
  api.get<{ results: ConfluenceResult[] }>('/confluence/scan/all').then((r) => r.data)

// ── Delta Paper Trading endpoints ───────────────────────────────────────

export interface DeltaTrade {
  id: string
  symbol: string
  side: string
  entry_price: number
  quantity: number
  stop_loss: number
  take_profit: number
  trailing_stop: number
  entry_time: number
  status: string
  current_price: number
  exit_price: number
  exit_time: number
  pnl: number
  pnl_pct: number
  fees: number
  signal_reason: string
}

export interface DeltaPortfolio {
  capital: number
  available: number
  unrealized_pnl: number
  realized_pnl: number
  total_pnl: number
  open_trades: DeltaTrade[]
  closed_trades: DeltaTrade[]
  win_rate: number
  sharpe: number
  max_drawdown_pct: number
  daily_pnl: number
  daily_trades: number
  equity_curve: { time: number; equity: number }[]
}

export interface DeltaStatus {
  running: boolean
  connected: boolean
  symbols: string[]
  prices: Record<string, number>
  tick_stats: { total: number; errors: number; out_of_order: number; symbols: number }
  orderbook_updates: number
  signals_generated: number
  portfolio: DeltaPortfolio
  snapshot: {
    capital: number
    available: number
    unrealized_pnl: number
    realized_pnl: number
    open_trades: number
    closed_trades: number
    win_rate: number
    sharpe: number
    max_drawdown_pct: number
    daily_pnl: number
    daily_trades: number
  }
}

export const startDelta = () =>
  api.post<{ status: string; symbols?: string[] }>('/delta/start').then((r) => r.data)

export const stopDelta = () =>
  api.post<{ status: string }>('/delta/stop').then((r) => r.data)

export const fetchDeltaStatus = () =>
  api.get<DeltaStatus>('/delta/status').then((r) => r.data)

export const fetchDeltaPortfolio = () =>
  api.get<DeltaPortfolio>('/delta/portfolio').then((r) => r.data)

export const closeDeltaPosition = (symbol: string) =>
  api.post<{ status: string; trade?: DeltaTrade }>(`/delta/close/${symbol}`).then((r) => r.data)

export const fetchDeltaEquityCurve = () =>
  api.get<{ time: number; equity: number }[]>('/delta/equity-curve').then((r) => r.data)
