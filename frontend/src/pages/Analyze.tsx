import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { motion, AnimatePresence } from 'framer-motion'
import { Target, Shield, BarChart2, Brain, RefreshCw, Trophy, TrendingUp, Crosshair, Wifi, WifiOff } from 'lucide-react'
import { Header } from '../components/layout/Header'
import { CandlestickChart } from '../components/charts/CandlestickChart'
import { SignalBadge } from '../components/common/SignalBadge'
import { AnimatedNumber } from '../components/common/AnimatedNumber'
import { PageLoader } from '../components/common/Loader'
import { fetchSignal, fetchHistory, fetchSignalMarkers, fetchTickers } from '../api/endpoints'
import { useAppStore } from '../store'

const INTERVALS = ['5m', '15m', '30m', '1h', '1d', '1w']

const FALLBACK_TICKERS = [
  'RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'HDFCBANK.NS', 'ICICIBANK.NS',
  'CRUDEOIL.MCX', 'GOLD.MCX', 'SILVER.MCX', 'NATURALGAS.MCX',
]

export function Analyze() {
  const { selectedTicker, setSelectedTicker, selectedInterval, setSelectedInterval, prices, wsConnected } = useAppStore()
  const [trigger, setTrigger] = useState(0)

  const { data: tickerList } = useQuery({
    queryKey: ['tickers'],
    queryFn: fetchTickers,
    staleTime: 300_000,
  })
  const TICKERS = tickerList?.length ? tickerList : FALLBACK_TICKERS

  // More days for longer timeframes
  const historyDays = selectedInterval === '1w' ? 1825
    : selectedInterval === '1d' ? 365
    : selectedInterval === '1h' ? 90
    : 30

  const { data: history, isLoading: histLoading } = useQuery({
    queryKey: ['history', selectedTicker, selectedInterval],
    queryFn: () => fetchHistory(selectedTicker, selectedInterval, historyDays),
    staleTime: 60_000,
  })

  const { data: signal, isLoading: sigLoading, isFetching } = useQuery({
    queryKey: ['signal', selectedTicker, selectedInterval, trigger],
    queryFn: () => fetchSignal(selectedTicker, selectedInterval),
    staleTime: 0,
  })

  const { data: optimized } = useQuery({
    queryKey: ['signal-markers', selectedTicker, selectedInterval, trigger],
    queryFn: () => fetchSignalMarkers(selectedTicker, selectedInterval, historyDays),
    staleTime: 60_000,
  })

  const livePrice = prices[selectedTicker]
  const bestStrat = optimized?.best_strategy
  const allStrats = optimized?.all_strategies ?? []
  const markers = optimized?.markers ?? []
  const activeTypes = optimized?.active_types ?? []
  const ensembleSize = optimized?.ensemble_size ?? 0

  return (
    <div>
      <Header title="Analyze" subtitle="Multi-strategy ensemble with entry / SL / TP" />

      {/* Controls */}
      <div className="flex flex-wrap items-center gap-3 mb-5">
        <select
          value={selectedTicker}
          onChange={(e) => setSelectedTicker(e.target.value)}
          className="bg-bg-card border border-bg-border text-text-primary rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-accent/50"
        >
          {TICKERS.map((t) => <option key={t} value={t}>{t}</option>)}
        </select>

        <div className="flex gap-1">
          {INTERVALS.map((iv) => (
            <button
              key={iv}
              onClick={() => setSelectedInterval(iv)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${selectedInterval === iv ? 'bg-accent text-bg-primary' : 'bg-bg-card border border-bg-border text-text-secondary hover:text-text-primary'}`}
            >
              {iv}
            </button>
          ))}
        </div>

        <button
          onClick={() => setTrigger((n) => n + 1)}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-accent/15 border border-accent/30 text-accent text-xs font-medium hover:bg-accent/25 transition-all"
        >
          <motion.div animate={isFetching ? { rotate: 360 } : {}} transition={{ duration: 0.6, repeat: isFetching ? Infinity : 0, ease: 'linear' }}>
            <RefreshCw size={12} />
          </motion.div>
          Generate Signal
        </button>
      </div>

      {histLoading ? (
        <PageLoader />
      ) : (
        <div className="flex flex-col gap-5">
          {/* Chart — full width */}
          <div className="bg-bg-card border border-bg-border rounded-xl p-4">
            <div className="flex items-center justify-between mb-3">
              <div>
                <div className="flex items-center gap-3">
                  <p className="text-sm font-semibold text-text-primary">{selectedTicker} — {selectedInterval}</p>
                  {livePrice && (
                    <motion.div
                      className="flex items-center gap-2"
                      key={livePrice.ltp}
                      initial={{ opacity: 0.6 }}
                      animate={{ opacity: 1 }}
                      transition={{ duration: 0.3 }}
                    >
                      <span className="font-mono text-base font-bold text-text-primary">
                        ₹{livePrice.ltp.toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                      </span>
                      <span className={`text-xs font-mono font-bold px-1.5 py-0.5 rounded ${livePrice.change_pct >= 0 ? 'bg-buy/15 text-buy' : 'bg-sell/15 text-sell'}`}>
                        {livePrice.change_pct >= 0 ? '+' : ''}{livePrice.change_pct.toFixed(2)}%
                      </span>
                    </motion.div>
                  )}
                </div>
                <div className="flex items-center gap-3 mt-0.5">
                  {livePrice && (
                    <span className="text-[11px] text-text-muted font-mono">
                      H: ₹{livePrice.high.toLocaleString('en-IN', { minimumFractionDigits: 2 })} · L: ₹{livePrice.low.toLocaleString('en-IN', { minimumFractionDigits: 2 })}
                    </span>
                  )}
                  {ensembleSize > 0 && (
                    <p className="text-[11px] text-accent">
                      Ensemble: {ensembleSize} strategies voting · Signals need 3+ agreement
                    </p>
                  )}
                </div>
              </div>
              <div className="flex items-center gap-1.5">
                {wsConnected ? (
                  <Wifi size={14} className="text-buy" />
                ) : (
                  <WifiOff size={14} className="text-sell" />
                )}
                <span className={`text-[10px] ${wsConnected ? 'text-buy' : 'text-sell'}`}>
                  {wsConnected ? 'LIVE' : 'OFFLINE'}
                </span>
              </div>
            </div>
            <CandlestickChart data={history ?? []} markers={markers} activeTypes={activeTypes} />
          </div>

          {/* Signal panel */}
          <AnimatePresence mode="wait">
            {sigLoading ? (
              <motion.div
                key="signal-loading"
                className="flex flex-col items-center justify-center gap-3 bg-bg-card border border-bg-border rounded-xl p-8"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
              >
                <motion.div animate={{ rotate: 360 }} transition={{ duration: 1, repeat: Infinity, ease: 'linear' }}>
                  <RefreshCw size={24} className="text-accent" />
                </motion.div>
                <p className="text-text-secondary text-sm">Generating signal...</p>
                <p className="text-text-muted text-xs">Running ML models + strategy optimization</p>
              </motion.div>
            ) : signal ? (
              <motion.div
                key={`${selectedTicker}-${selectedInterval}-${trigger}`}
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: 20 }}
                transition={{ duration: 0.3 }}
              >
                {/* Responsive grid for signal panels below chart */}
                <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
                  {/* Signal header */}
                  <div className="bg-bg-card border border-bg-border rounded-xl p-4">
                    <div className="flex items-center justify-between mb-3">
                      <p className="text-xs text-text-muted uppercase tracking-widest">Signal</p>
                      <SignalBadge signal={signal.signal} size="lg" animate />
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-text-secondary text-sm">Confidence</span>
                      <span className="font-mono text-accent font-bold">{(signal.confidence * 100).toFixed(0)}%</span>
                    </div>
                    <div className="mt-2 h-1.5 bg-bg-hover rounded-full overflow-hidden">
                      <motion.div
                        className="h-full rounded-full bg-accent"
                        initial={{ width: 0 }}
                        animate={{ width: `${signal.confidence * 100}%` }}
                        transition={{ duration: 0.7, ease: 'easeOut' }}
                      />
                    </div>
                  </div>

                  {/* Entry / SL / TP */}
                  <div className="bg-bg-card border border-bg-border rounded-xl p-4 space-y-3">
                    <p className="text-xs text-text-muted uppercase tracking-widest">Risk Levels</p>
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2 text-sm text-text-secondary"><Target size={14} className="text-accent" />Entry</div>
                      <AnimatedNumber value={signal.entry_price} prefix="₹" className="font-mono font-semibold text-text-primary" />
                    </div>
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2 text-sm text-text-secondary"><Shield size={14} className="text-sell" />Stop Loss</div>
                      <AnimatedNumber value={signal.stop_loss ?? 0} prefix="₹" className="font-mono font-semibold text-sell" />
                    </div>
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2 text-sm text-text-secondary"><BarChart2 size={14} className="text-buy" />Take Profit</div>
                      <AnimatedNumber value={signal.take_profit ?? 0} prefix="₹" className="font-mono font-semibold text-buy" />
                    </div>
                    <div className="flex items-center justify-between border-t border-bg-border pt-2">
                      <span className="text-sm text-text-secondary">Position Size</span>
                      <span className="font-mono font-bold text-hold">{((signal.position_size_pct ?? 0)).toFixed(1)}% capital</span>
                    </div>
                  </div>

                  {/* Model consensus */}
                  <div className="bg-bg-card border border-bg-border rounded-xl p-4">
                    <div className="flex items-center gap-2 mb-3">
                      <Brain size={14} className="text-accent" />
                      <p className="text-xs text-text-muted uppercase tracking-widest">Model Consensus</p>
                    </div>
                    {signal.rationale?.model_signals && Object.entries(signal.rationale.model_signals).map(([model, sig]: [string, any]) => (
                      <div key={model} className="flex items-center justify-between py-1.5 border-b border-bg-border/50 last:border-0">
                        <span className="text-sm text-text-secondary capitalize">{model === 'rf' ? 'Random Forest' : model.toUpperCase()}</span>
                        <SignalBadge signal={(sig?.signal ?? 'HOLD') as 'BUY' | 'SELL' | 'HOLD'} size="sm" />
                      </div>
                    ))}
                  </div>

                  {/* Indicators */}
                  <div className="bg-bg-card border border-bg-border rounded-xl p-4">
                    <p className="text-xs text-text-muted uppercase tracking-widest mb-3">Key Indicators</p>
                    <div className="grid grid-cols-2 gap-2 text-sm">
                      {[
                        { label: 'RSI(14)', value: signal.rationale?.rsi_14?.toFixed(1) },
                        { label: 'MACD', value: signal.rationale?.macd?.toFixed(2) },
                        { label: 'VWAP', value: signal.rationale?.vwap ? `₹${signal.rationale.vwap.toFixed(0)}` : undefined },
                        { label: 'ATR(14)', value: signal.rationale?.atr_14?.toFixed(2) },
                      ].map(({ label, value }) => (
                        <div key={label} className="bg-bg-hover rounded-lg px-2.5 py-2">
                          <p className="text-[11px] text-text-muted">{label}</p>
                          <p className="font-mono font-medium text-text-primary">{value ?? '—'}</p>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Strategy Ensemble — spans 2 cols on md+ */}
                  {allStrats.length > 0 && (
                    <div className="bg-bg-card border border-accent/30 rounded-xl p-4 md:col-span-2">
                      <div className="flex items-center justify-between mb-3">
                        <div className="flex items-center gap-2">
                          <Trophy size={14} className="text-accent" />
                          <p className="text-xs text-text-muted uppercase tracking-widest">Strategy Ensemble</p>
                        </div>
                        <span className="bg-accent/15 text-accent text-[10px] px-2 py-0.5 rounded font-bold">
                          {ensembleSize} active
                        </span>
                      </div>

                      {bestStrat && (
                        <div className="mb-3 p-2 bg-accent/5 rounded-lg border border-accent/20">
                          <p className="text-[10px] text-text-muted mb-1">Top Performer</p>
                          <div className="flex items-center gap-2">
                            <span className="text-accent text-sm font-bold">{bestStrat.name}</span>
                            <span className="bg-buy/15 text-buy text-[10px] px-1.5 py-0.5 rounded">
                              {(bestStrat.win_rate * 100).toFixed(0)}% win
                            </span>
                            <span className={`text-[10px] font-mono ${bestStrat.total_return_pct >= 0 ? 'text-buy' : 'text-sell'}`}>
                              {bestStrat.total_return_pct >= 0 ? '+' : ''}{bestStrat.total_return_pct.toFixed(1)}%
                            </span>
                          </div>
                        </div>
                      )}

                      <div className="grid grid-cols-1 md:grid-cols-2 gap-x-4 gap-y-1.5">
                        <p className="text-[10px] text-text-muted uppercase tracking-wider mb-1 md:col-span-2">Strategies by Weight</p>
                        {allStrats.map((s, idx) => (
                          <div key={s.key} className="flex items-center gap-1.5">
                            <span className={`w-1.5 h-1.5 rounded-full ${s.active ? 'bg-accent' : 'bg-text-muted/30'}`} />
                            <div className="flex-1 h-1.5 bg-bg-hover rounded-full overflow-hidden">
                              <motion.div
                                className={`h-full rounded-full ${s.active ? (idx === 0 ? 'bg-accent' : 'bg-accent/60') : 'bg-text-muted/20'}`}
                                initial={{ width: 0 }}
                                animate={{ width: `${Math.min(Math.max(s.weight ?? s.win_rate * 100, 5), 100)}%` }}
                                transition={{ duration: 0.5, delay: idx * 0.06 }}
                              />
                            </div>
                            <span className={`text-[11px] w-28 truncate ${s.active ? 'text-text-secondary' : 'text-text-muted'}`}>{s.name}</span>
                            <span className={`text-[10px] font-mono ${s.win_rate >= 0.5 ? 'text-buy' : 'text-sell'}`}>
                              {(s.win_rate * 100).toFixed(0)}%
                            </span>
                            {s.weight != null && (
                              <span className="text-[9px] font-mono text-text-muted w-8 text-right">
                                {s.weight.toFixed(0)}%
                              </span>
                            )}
                          </div>
                        ))}
                      </div>

                      <p className="text-[10px] text-text-muted mt-3 text-center">
                        {selectedInterval === '1d' || selectedInterval === '1w'
                          ? 'Swing/Invest: 5+ strategies must agree · 20-day cooldown'
                          : 'BUY/SELL requires 3+ strategies agreeing with 25%+ combined weight'}
                      </p>
                    </div>
                  )}

                  {/* Trade Signals — spans full width */}
                  {markers.length > 0 && (
                    <div className="bg-bg-card border border-accent/30 rounded-xl p-4 md:col-span-2 xl:col-span-3">
                      <div className="flex items-center justify-between mb-3">
                        <div className="flex items-center gap-2">
                          <Crosshair size={14} className="text-accent" />
                          <p className="text-xs text-text-muted uppercase tracking-widest">Trade Signals</p>
                        </div>
                        <span className="bg-accent/15 text-accent text-[10px] px-2 py-0.5 rounded font-bold">
                          {markers.length} signals
                        </span>
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3 max-h-96 overflow-y-auto pr-1">
                        {[...markers].reverse().map((m, idx) => {
                          const isBuy = m.signal === 'BUY'
                          const dateStr = new Date(m.time * 1000).toLocaleString('en-IN', {
                            month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false
                          })

                          return (
                            <motion.div
                              key={m.time}
                              className={`p-3 rounded-lg border ${isBuy ? 'border-buy/20 bg-buy/5' : 'border-sell/20 bg-sell/5'}`}
                              initial={{ opacity: 0, y: 10 }}
                              animate={{ opacity: 1, y: 0 }}
                              transition={{ delay: idx * 0.05 }}
                            >
                              <div className="flex items-center justify-between mb-2">
                                <div className="flex items-center gap-2">
                                  <span className={`text-xs font-bold px-2 py-0.5 rounded ${isBuy ? 'bg-buy/20 text-buy' : 'bg-sell/20 text-sell'}`}>
                                    {m.signal}
                                  </span>
                                  <span className="text-[11px] text-text-muted">{dateStr}</span>
                                </div>
                                {m.win_probability != null && (
                                  <div className="flex items-center gap-1">
                                    <TrendingUp size={11} className={m.win_probability >= 0.55 ? 'text-buy' : 'text-hold'} />
                                    <span className={`text-xs font-bold font-mono ${m.win_probability >= 0.6 ? 'text-buy' : m.win_probability >= 0.5 ? 'text-hold' : 'text-sell'}`}>
                                      {(m.win_probability * 100).toFixed(0)}% win
                                    </span>
                                  </div>
                                )}
                              </div>

                              <div className="grid grid-cols-2 gap-x-3 gap-y-1.5 text-[11px]">
                                <div className="flex justify-between">
                                  <span className="text-text-muted flex items-center gap-1"><Target size={10} className="text-accent" />Entry</span>
                                  <span className="font-mono font-semibold text-text-primary">₹{m.price.toFixed(2)}</span>
                                </div>
                                {m.stop_loss != null && (
                                  <div className="flex justify-between">
                                    <span className="text-text-muted flex items-center gap-1"><Shield size={10} className="text-sell" />SL</span>
                                    <span className="font-mono font-semibold text-sell">₹{m.stop_loss.toFixed(2)}</span>
                                  </div>
                                )}
                                {m.target != null && (
                                  <div className="flex justify-between">
                                    <span className="text-text-muted flex items-center gap-1"><BarChart2 size={10} className="text-buy" />Target</span>
                                    <span className="font-mono font-semibold text-buy">₹{m.target.toFixed(2)}</span>
                                  </div>
                                )}
                                {m.trailing_sl != null && (
                                  <div className="flex justify-between">
                                    <span className="text-text-muted flex items-center gap-1"><TrendingUp size={10} className="text-[#fbbf24]" />Trail SL</span>
                                    <span className="font-mono font-semibold text-[#fbbf24]">₹{m.trailing_sl.toFixed(2)}</span>
                                  </div>
                                )}
                              </div>

                              <div className="flex items-center gap-3 mt-2 pt-1.5 border-t border-bg-border/30 text-[10px]">
                                {m.rr_ratio != null && (
                                  <span className="text-text-muted">
                                    R:R <span className={`font-mono font-bold ${m.rr_ratio >= 1.5 ? 'text-buy' : 'text-hold'}`}>1:{m.rr_ratio.toFixed(1)}</span>
                                  </span>
                                )}
                                {m.sl_pct != null && (
                                  <span className="text-text-muted">SL <span className="font-mono text-sell">{m.sl_pct}%</span></span>
                                )}
                                {m.tp_pct != null && (
                                  <span className="text-text-muted">TP <span className="font-mono text-buy">{m.tp_pct}%</span></span>
                                )}
                                {m.agreeing != null && (
                                  <span className="text-text-muted">{m.agreeing}/{m.total_active} agree</span>
                                )}
                              </div>
                            </motion.div>
                          )
                        })}
                      </div>

                      <p className="text-[10px] text-text-muted mt-3 text-center">
                        {selectedInterval === '1d' || selectedInterval === '1w'
                          ? 'SL: 2x ATR · Target: 4x ATR (1:2 R:R) · Trailing SL: 3.5x ATR'
                          : 'SL: 1.5x ATR · Target: 2.5x ATR · Trailing SL: 3.5x ATR'}
                      </p>
                    </div>
                  )}
                </div>

                {/* Signal Source badge */}
                <div className="text-center mt-4">
                  <span className="text-[10px] text-text-muted">
                    Signal via {signal.rationale?.signal_source === 'ml_ensemble' ? 'ML Ensemble (LSTM + RF + PPO)' : 'Technical Indicators'} · Chart: {ensembleSize}-strategy ensemble
                  </span>
                </div>
              </motion.div>
            ) : null}
          </AnimatePresence>
        </div>
      )}
    </div>
  )
}
