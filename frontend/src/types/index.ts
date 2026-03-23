export type SignalType = 'BUY' | 'SELL' | 'HOLD'

export interface ModelSignals {
  lstm: string
  rl: string
  rf: string
}

export interface ModelVersions {
  lstm: number
  rl: number
  rf: number
}

export interface ModelSignalDetail {
  signal: string
  prob?: number
  conf?: number
}

export interface MethodRanking {
  key: string
  name: string
  score: number
  description: string
}

export interface RationaleDetail {
  rsi_14?: number
  macd?: number
  macd_signal?: number
  macd_cross?: string
  vwap?: number
  atr_14?: number
  bb_position?: string
  price_vs_vwap?: string
  model_signals?: Record<string, ModelSignalDetail>
  override?: string
  signal_source?: string
  ta_method_votes?: Record<string, string>
  recommended_method?: string
  recommended_method_name?: string
  recommended_reason?: string
  method_rankings?: MethodRanking[]
}

export interface SignalResponse {
  signal_id?: number
  ticker: string
  interval: string
  signal: SignalType
  confidence: number
  entry_price: number
  stop_loss?: number
  take_profit?: number
  sl_pct?: number
  tp_pct?: number
  rr_ratio?: number
  position_size_pct?: number
  model_versions?: Record<string, number | null>
  rationale?: RationaleDetail
  win_rate?: number
  error?: string
}

export interface WatchlistItem {
  ticker: string
  display_name: string
  exchange: string
  asset_type: 'equity' | 'commodity'
  latest_signal: SignalResponse | null
  live_price?: number
  change_pct?: number
  high?: number
  low?: number
  volume?: number
  // convenience getters (populated by fetchWatchlist transform)
  signal?: SignalType
  confidence?: number
  entry_price?: number
  stop_loss?: number
  take_profit?: number
}

export interface HistoryBar {
  time: number
  open: number
  high: number
  low: number
  close: number
  volume: number
}

export interface BacktestResponse {
  ticker: string
  interval: string
  days: number
  sharpe_ratio: number
  win_rate: number
  max_drawdown_pct: number
  total_trades: number
  total_return_pct: number
}

export interface Position {
  symbol: string
  qty: number
  avg_price: number
  ltp: number
  pnl: number
  pnl_pct: number
  side: string
}

export interface Holding {
  symbol: string
  qty: number
  avg_price: number
  ltp: number
  market_val: number
  pnl: number
  pnl_pct: number
}

export interface FundItem {
  title: string
  equityAmount: number
  commodityAmount: number
}

export interface PortfolioResponse {
  positions: Position[]
  holdings: Holding[]
  funds: FundItem[]
  error?: string
}

export interface ModelInfo {
  ticker: string
  model_type: string
  version: number
  sharpe: number
  win_rate: number
  max_drawdown: number
  trained_at: string
  is_champion: boolean
}

export interface ScannerRow {
  ticker: string
  signal: SignalType
  confidence: number
  entry_price: number
  stop_loss: number
  take_profit: number
}

export interface PriceUpdate {
  type: 'price_update'
  data: Record<string, { ltp: number; change_pct: number; high: number; low: number }>
}
