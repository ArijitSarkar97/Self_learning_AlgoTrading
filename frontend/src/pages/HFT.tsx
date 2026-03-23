import { useState, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Zap, Activity, BarChart3, TrendingUp, TrendingDown,
  Play, BookOpen, ArrowUpDown, Gauge, Layers,
  ChevronDown, ChevronUp, Radio, Database, AlertTriangle,
} from 'lucide-react'
import { Header } from '../components/layout/Header'
import clsx from 'clsx'
import {
  fetchHFTStats, fetchHFTSymbols, fetchHFTSignals, simulateHFT,
  fetchHFTOrderBook, fetchHFTFlow, fetchHFTFeatures, fetchHFTConfig,
  type HFTStats, type HFTSymbolSummary, type HFTSignalItem,
  type OrderBookData, type OrderFlowData, type MicroFeatures,
} from '../api/endpoints'

// ── Small metric component ─────────────────────────────────────────────

function Metric({ label, value, suffix, good, mono }: {
  label: string; value: string | number; suffix?: string; good?: boolean; mono?: boolean
}) {
  return (
    <div>
      <p className="text-[10px] text-text-muted uppercase tracking-wider mb-0.5">{label}</p>
      <p className={clsx('text-sm font-semibold',
        mono && 'font-mono',
        good === undefined ? 'text-text-primary' : good ? 'text-buy' : 'text-sell'
      )}>
        {value}{suffix}
      </p>
    </div>
  )
}

// ── Pipeline stats header ──────────────────────────────────────────────

function PipelineStats({ stats }: { stats: HFTStats }) {
  return (
    <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3 mb-5">
      {[
        { label: 'Total Ticks', value: stats.total_ticks.toLocaleString(), icon: Activity },
        { label: 'Symbols', value: stats.symbols, icon: Layers },
        { label: 'Signals', value: stats.total_signals.toLocaleString(), icon: Zap },
        { label: 'Parse Errors', value: stats.parse_errors, icon: AlertTriangle, bad: stats.parse_errors > 0 },
        { label: 'Out of Order', value: stats.out_of_order, icon: ArrowUpDown },
        { label: 'OB Symbols', value: stats.order_book_symbols, icon: BookOpen },
        { label: 'Written', value: stats.storage_written.toLocaleString(), icon: Database },
        { label: 'Buffered', value: stats.storage_buffered, icon: Radio },
      ].map((m) => (
        <div key={m.label} className="bg-bg-card border border-bg-border rounded-xl p-3 shadow-card">
          <div className="flex items-center gap-1.5 mb-1">
            <m.icon size={11} className="text-text-muted" />
            <span className="text-[10px] text-text-muted uppercase tracking-wider">{m.label}</span>
          </div>
          <p className={clsx('text-lg font-bold font-mono',
            m.bad ? 'text-sell' : 'text-text-primary'
          )}>{m.value}</p>
        </div>
      ))}
    </div>
  )
}

// ── Symbol row ─────────────────────────────────────────────────────────

function SymbolRow({ sym, selected, onClick }: {
  sym: HFTSymbolSummary; selected: boolean; onClick: () => void
}) {
  return (
    <button
      onClick={onClick}
      className={clsx(
        'w-full text-left px-3 py-2.5 rounded-lg transition-all border',
        selected
          ? 'bg-accent/10 border-accent/30 shadow-sm'
          : 'bg-bg-card border-bg-border hover:border-accent/20 hover:bg-bg-hover'
      )}
    >
      <div className="flex items-center justify-between mb-1">
        <span className="text-sm font-semibold text-text-primary truncate">{sym.symbol.split(':')[1] || sym.symbol}</span>
        <span className="text-xs font-mono text-text-secondary">{sym.ltp > 0 ? sym.ltp.toFixed(2) : '—'}</span>
      </div>
      <div className="flex items-center gap-3 text-[10px]">
        <span className="text-text-muted">{sym.tick_count.toLocaleString()} ticks</span>
        <span className={clsx(sym.imbalance > 0 ? 'text-buy' : sym.imbalance < 0 ? 'text-sell' : 'text-text-muted')}>
          imb {sym.imbalance > 0 ? '+' : ''}{(sym.imbalance * 100).toFixed(1)}%
        </span>
        <span className={clsx(sym.net_delta > 0 ? 'text-buy' : sym.net_delta < 0 ? 'text-sell' : 'text-text-muted')}>
          δ {sym.net_delta > 0 ? '+' : ''}{sym.net_delta.toLocaleString()}
        </span>
        {sym.signal_count > 0 && (
          <span className="text-accent">{sym.signal_count} sig</span>
        )}
      </div>
    </button>
  )
}

// ── Order book visual ──────────────────────────────────────────────────

function OrderBookPanel({ data }: { data: OrderBookData }) {
  const maxQty = Math.max(
    ...data.bids.map(l => l.quantity),
    ...data.asks.map(l => l.quantity),
    1
  )

  return (
    <div className="bg-bg-card border border-bg-border rounded-xl p-4 shadow-card">
      <h3 className="text-sm font-semibold text-text-primary flex items-center gap-2 mb-3">
        <BookOpen size={14} className="text-accent" />
        Order Book
      </h3>

      {/* Summary metrics */}
      <div className="grid grid-cols-4 gap-2 mb-3 bg-bg-primary/50 rounded-lg p-2">
        <Metric label="Mid" value={data.mid_price.toFixed(2)} mono />
        <Metric label="Spread" value={data.spread_bps.toFixed(1)} suffix="bps" />
        <Metric label="Imbalance" value={(data.imbalance * 100).toFixed(1)} suffix="%" good={data.imbalance > 0} />
        <Metric label="W.Mid" value={data.weighted_mid.toFixed(2)} mono />
      </div>

      {/* Depth bars */}
      <div className="space-y-0.5">
        {/* Asks (reversed: best ask at bottom) */}
        {[...data.asks].reverse().map((level, i) => (
          <div key={`a${i}`} className="flex items-center gap-2 h-6">
            <span className="w-16 text-right text-[10px] font-mono text-sell">{level.price.toFixed(2)}</span>
            <div className="flex-1 flex justify-end">
              <div
                className="h-4 bg-sell/20 rounded-r"
                style={{ width: `${(level.quantity / maxQty) * 100}%` }}
              />
            </div>
            <span className="w-14 text-right text-[10px] font-mono text-text-muted">{level.quantity.toLocaleString()}</span>
          </div>
        ))}

        {/* Spread line */}
        <div className="flex items-center gap-2 py-1">
          <span className="w-16 text-right text-[10px] text-accent font-medium">Spread</span>
          <div className="flex-1 border-t border-dashed border-accent/30" />
          <span className="w-14 text-right text-[10px] text-accent font-mono">{data.spread.toFixed(2)}</span>
        </div>

        {/* Bids (best bid at top) */}
        {data.bids.map((level, i) => (
          <div key={`b${i}`} className="flex items-center gap-2 h-6">
            <span className="w-16 text-right text-[10px] font-mono text-buy">{level.price.toFixed(2)}</span>
            <div className="flex-1">
              <div
                className="h-4 bg-buy/20 rounded-l"
                style={{ width: `${(level.quantity / maxQty) * 100}%` }}
              />
            </div>
            <span className="w-14 text-right text-[10px] font-mono text-text-muted">{level.quantity.toLocaleString()}</span>
          </div>
        ))}
      </div>

      {/* Depth summary */}
      <div className="mt-3 flex items-center gap-2">
        <span className="text-[10px] text-buy">Bid: {data.bid_depth.toLocaleString()}</span>
        <div className="flex-1 h-1.5 bg-bg-primary rounded-full overflow-hidden flex">
          <div className="h-full bg-buy/40" style={{ width: `${(data.bid_depth / Math.max(data.bid_depth + data.ask_depth, 1)) * 100}%` }} />
          <div className="h-full bg-sell/40 flex-1" />
        </div>
        <span className="text-[10px] text-sell">Ask: {data.ask_depth.toLocaleString()}</span>
      </div>
    </div>
  )
}

// ── Order flow panel ───────────────────────────────────────────────────

function FlowPanel({ data }: { data: OrderFlowData }) {
  const totalVol = data.buy_volume + data.sell_volume
  const buyPct = totalVol > 0 ? (data.buy_volume / totalVol) * 100 : 50

  return (
    <div className="bg-bg-card border border-bg-border rounded-xl p-4 shadow-card">
      <h3 className="text-sm font-semibold text-text-primary flex items-center gap-2 mb-3">
        <ArrowUpDown size={14} className="text-accent" />
        Order Flow
      </h3>

      <div className="grid grid-cols-3 gap-3 mb-3">
        <Metric label="Net Delta" value={data.net_delta > 0 ? `+${data.net_delta.toLocaleString()}` : data.net_delta.toLocaleString()} good={data.net_delta > 0} mono />
        <Metric label="Cum. Delta" value={data.cumulative_delta.toLocaleString()} good={data.cumulative_delta > 0} mono />
        <Metric label="Trades/sec" value={data.trades_per_second.toFixed(1)} mono />
      </div>

      {/* Buy/Sell volume bar */}
      <div className="mb-3">
        <div className="flex justify-between text-[10px] mb-1">
          <span className="text-buy">Buy: {data.buy_volume.toLocaleString()}</span>
          <span className="text-sell">Sell: {data.sell_volume.toLocaleString()}</span>
        </div>
        <div className="h-3 bg-bg-primary rounded-full overflow-hidden flex">
          <div className="h-full bg-buy/60 rounded-l-full transition-all" style={{ width: `${buyPct}%` }} />
          <div className="h-full bg-sell/60 rounded-r-full flex-1" />
        </div>
      </div>

      <div className="grid grid-cols-3 gap-3">
        <Metric label="Agg Buy" value={`${(data.aggressive_buy_ratio * 100).toFixed(0)}%`} good={data.aggressive_buy_ratio > 0.5} />
        <Metric label="Agg Sell" value={`${(data.aggressive_sell_ratio * 100).toFixed(0)}%`} good={data.aggressive_sell_ratio < 0.3} />
        <Metric label="VWAP" value={data.vwap > 0 ? data.vwap.toFixed(2) : '—'} mono />
      </div>

      <div className="grid grid-cols-2 gap-3 mt-3">
        <Metric label="Avg Trade Size" value={data.avg_trade_size.toFixed(0)} mono />
        <Metric label="Price Impact" value={`${data.price_impact_bps.toFixed(2)} bps`} />
      </div>
    </div>
  )
}

// ── Features panel ─────────────────────────────────────────────────────

function FeaturesPanel({ data }: { data: MicroFeatures }) {
  const features = [
    { label: 'Spread', value: `${data.spread_bps.toFixed(1)} bps`, z: data.spread_z_score },
    { label: 'Imbalance L1', value: `${(data.imbalance_l1 * 100).toFixed(1)}%`, good: data.imbalance_l1 > 0 },
    { label: 'Imbalance L5', value: `${(data.imbalance_l5 * 100).toFixed(1)}%`, good: data.imbalance_l5 > 0 },
    { label: 'W. Imbalance', value: `${(data.weighted_imbalance * 100).toFixed(1)}%`, good: data.weighted_imbalance > 0 },
    { label: 'Depth Ratio', value: data.depth_ratio.toFixed(2) },
    { label: 'Velocity', value: `${data.price_velocity.toFixed(2)} bps/s`, good: data.price_velocity > 0 },
    { label: 'Volatility', value: `${data.price_volatility.toFixed(1)} bps` },
    { label: 'Intensity', value: `${data.trade_intensity.toFixed(1)}/s` },
    { label: 'Vol Spike', value: `${data.volume_spike.toFixed(1)}x`, good: data.volume_spike < 3 },
    { label: 'VWAP Dev', value: `${data.vwap_deviation_bps.toFixed(1)} bps`, good: data.vwap_deviation_bps > 0 },
    { label: 'EMA Imb', value: `${(data.ema_imbalance * 100).toFixed(1)}%`, good: data.ema_imbalance > 0 },
    { label: 'EMA Spread', value: `${data.ema_spread.toFixed(1)} bps` },
  ]

  return (
    <div className="bg-bg-card border border-bg-border rounded-xl p-4 shadow-card">
      <h3 className="text-sm font-semibold text-text-primary flex items-center gap-2 mb-3">
        <Gauge size={14} className="text-accent" />
        Microstructure Features
      </h3>

      <div className="grid grid-cols-3 sm:grid-cols-4 gap-x-4 gap-y-2.5">
        {features.map((f) => (
          <div key={f.label}>
            <p className="text-[10px] text-text-muted uppercase tracking-wider">{f.label}</p>
            <p className={clsx(
              'text-xs font-mono font-semibold',
              f.good === undefined ? 'text-text-primary' : f.good ? 'text-buy' : 'text-sell'
            )}>
              {f.value}
              {f.z !== undefined && (
                <span className="text-text-muted ml-1">(z={f.z.toFixed(1)})</span>
              )}
            </p>
          </div>
        ))}
      </div>
    </div>
  )
}

// ── Signal list ────────────────────────────────────────────────────────

function SignalList({ signals }: { signals: HFTSignalItem[] }) {
  if (signals.length === 0) {
    return (
      <div className="bg-bg-card border border-bg-border rounded-xl p-4 shadow-card">
        <h3 className="text-sm font-semibold text-text-primary flex items-center gap-2 mb-3">
          <Zap size={14} className="text-accent" />
          Signals
        </h3>
        <p className="text-text-muted text-xs text-center py-6">No signals generated yet</p>
      </div>
    )
  }

  return (
    <div className="bg-bg-card border border-bg-border rounded-xl p-4 shadow-card">
      <h3 className="text-sm font-semibold text-text-primary flex items-center gap-2 mb-3">
        <Zap size={14} className="text-accent" />
        Signals
        <span className="text-[10px] bg-accent/15 text-accent rounded-full px-2 py-0.5 ml-auto">{signals.length}</span>
      </h3>
      <div className="space-y-1.5 max-h-80 overflow-y-auto">
        {signals.map((s, i) => (
          <motion.div
            key={`${s.timestamp}-${i}`}
            className={clsx(
              'flex items-center gap-2 px-3 py-2 rounded-lg border text-xs',
              s.side === 'BUY'
                ? 'bg-buy/5 border-buy/20'
                : 'bg-sell/5 border-sell/20'
            )}
            initial={{ opacity: 0, x: -8 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: i * 0.03 }}
          >
            <div className={clsx(
              'w-5 h-5 rounded flex items-center justify-center',
              s.side === 'BUY' ? 'bg-buy/20' : 'bg-sell/20'
            )}>
              {s.side === 'BUY' ? <TrendingUp size={10} className="text-buy" /> : <TrendingDown size={10} className="text-sell" />}
            </div>
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2">
                <span className={clsx('font-semibold', s.side === 'BUY' ? 'text-buy' : 'text-sell')}>{s.side}</span>
                <span className="text-text-muted truncate">{s.symbol.split(':')[1] || s.symbol}</span>
                <span className="text-accent text-[10px] bg-accent/10 rounded px-1.5 py-0.5">{s.signal_type}</span>
              </div>
              <p className="text-[10px] text-text-muted truncate mt-0.5">{s.reason}</p>
            </div>
            <div className="text-right shrink-0">
              <p className="font-mono text-text-secondary">{s.mid_price.toFixed(2)}</p>
              <p className="text-[10px] text-text-muted">conf {(s.confidence * 100).toFixed(0)}%</p>
            </div>
          </motion.div>
        ))}
      </div>
    </div>
  )
}

// ── Main HFT page ──────────────────────────────────────────────────────

export function HFT() {
  const [selectedSymbol, setSelectedSymbol] = useState<string | null>(null)
  const [simulating, setSimulating] = useState(false)
  const [simulatingSymbol, setSimulatingSymbol] = useState<string | null>(null)
  const [simTicks, setSimTicks] = useState(300)
  const [simTrend, setSimTrend] = useState(0.1)
  const [detailOpen, setDetailOpen] = useState(true)

  // Pipeline stats
  const { data: stats, refetch: refetchStats } = useQuery({
    queryKey: ['hft-stats'],
    queryFn: fetchHFTStats,
    refetchInterval: 5000,
  })

  // Config symbols (always available)
  const { data: hftConfig } = useQuery({
    queryKey: ['hft-config'],
    queryFn: fetchHFTConfig,
    staleTime: Infinity,
  })

  const configSymbols: string[] = useMemo(() => {
    if (!hftConfig) return []
    return (hftConfig.symbols as string[]) ?? []
  }, [hftConfig])

  // Live symbol data
  const { data: liveSymbols, refetch: refetchSymbols } = useQuery({
    queryKey: ['hft-symbols'],
    queryFn: fetchHFTSymbols,
    refetchInterval: 5000,
  })

  // Merge: config symbols + any live data
  const allSymbols = useMemo(() => {
    const seen = new Set<string>()
    const result: { symbol: string; live: HFTSymbolSummary | null }[] = []
    // Live symbols first
    for (const s of liveSymbols ?? []) {
      seen.add(s.symbol)
      result.push({ symbol: s.symbol, live: s })
    }
    // Then config symbols not yet live
    for (const sym of configSymbols) {
      if (!seen.has(sym)) {
        seen.add(sym)
        result.push({ symbol: sym, live: null })
      }
    }
    return result
  }, [liveSymbols, configSymbols])

  // Signals
  const { data: signals } = useQuery({
    queryKey: ['hft-signals', selectedSymbol],
    queryFn: () => fetchHFTSignals(selectedSymbol || undefined, 50),
    refetchInterval: 3000,
  })

  // Detail data for selected symbol
  const { data: orderBook } = useQuery({
    queryKey: ['hft-ob', selectedSymbol],
    queryFn: () => fetchHFTOrderBook(selectedSymbol!),
    enabled: !!selectedSymbol,
    refetchInterval: 3000,
  })

  const { data: flow } = useQuery({
    queryKey: ['hft-flow', selectedSymbol],
    queryFn: () => fetchHFTFlow(selectedSymbol!),
    enabled: !!selectedSymbol,
    refetchInterval: 3000,
  })

  const { data: features } = useQuery({
    queryKey: ['hft-features', selectedSymbol],
    queryFn: () => fetchHFTFeatures(selectedSymbol!),
    enabled: !!selectedSymbol,
    refetchInterval: 3000,
  })

  const handleSimulate = async (sym?: string) => {
    const target = sym || selectedSymbol || 'NSE:RELIANCE-EQ'
    setSimulating(true)
    setSimulatingSymbol(target)
    try {
      await simulateHFT(target, simTicks, simTrend)
      refetchStats()
      refetchSymbols()
      setSelectedSymbol(target)
    } catch (e) {
      console.error('Simulation failed:', e)
    } finally {
      setSimulating(false)
      setSimulatingSymbol(null)
    }
  }

  return (
    <div>
      <Header
        title="HFT Pipeline"
        subtitle="Real-time tick data, order book, order flow & microstructure signals"
        onRefresh={() => { refetchStats(); refetchSymbols() }}
      />

      {/* Live / Simulate status */}
      <div className="flex items-center gap-3 mb-4">
        <div className={clsx(
          'flex items-center gap-2 px-3 py-1.5 rounded-lg border text-xs font-medium',
          stats?.is_live
            ? 'bg-buy/10 border-buy/30 text-buy'
            : 'bg-bg-card border-bg-border text-text-muted'
        )}>
          <Radio size={12} />
          {stats?.is_live ? 'LIVE' : 'Offline'}
        </div>

        {/* Simulate controls */}
        <div className="flex items-center gap-2 ml-auto">
          <div className="flex items-center gap-1.5">
            <label className="text-[10px] text-text-muted">Ticks</label>
            <input
              type="number" value={simTicks}
              onChange={e => setSimTicks(Number(e.target.value))}
              className="w-20 bg-bg-card border border-bg-border text-text-primary rounded px-2 py-1 text-xs focus:outline-none focus:border-accent/50"
            />
          </div>
          <div className="flex items-center gap-1.5">
            <label className="text-[10px] text-text-muted">Trend</label>
            <input
              type="number" value={simTrend} step={0.05}
              onChange={e => setSimTrend(Number(e.target.value))}
              className="w-20 bg-bg-card border border-bg-border text-text-primary rounded px-2 py-1 text-xs focus:outline-none focus:border-accent/50"
            />
          </div>
          <button
            onClick={() => handleSimulate()}
            disabled={simulating}
            className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-accent/15 border border-accent/30 text-accent text-xs font-medium hover:bg-accent/25 disabled:opacity-50 transition-all"
          >
            {simulating ? (
              <div className="w-3 h-3 border-2 border-accent/30 border-t-accent rounded-full animate-spin" />
            ) : (
              <Play size={12} />
            )}
            {simulating ? 'Simulating...' : 'Simulate'}
          </button>
        </div>
      </div>

      {/* Pipeline stats */}
      {stats && <PipelineStats stats={stats} />}

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
        {/* Symbol list — left panel */}
        <div className="lg:col-span-1">
          <div className="bg-bg-card border border-bg-border rounded-xl p-3 shadow-card sticky top-4">
            <h3 className="text-sm font-semibold text-text-primary flex items-center gap-2 mb-2.5 px-1">
              <Layers size={14} className="text-accent" />
              Symbols
              <span className="text-[10px] text-text-muted ml-auto">{allSymbols.length}</span>
            </h3>

            <div className="space-y-1.5 max-h-[calc(100vh-380px)] overflow-y-auto pr-1">
              {allSymbols.map(({ symbol, live }) => (
                live ? (
                  <SymbolRow
                    key={symbol} sym={live}
                    selected={selectedSymbol === symbol}
                    onClick={() => setSelectedSymbol(symbol === selectedSymbol ? null : symbol)}
                  />
                ) : (
                  <div
                    key={symbol}
                    onClick={() => setSelectedSymbol(symbol === selectedSymbol ? null : symbol)}
                    className={clsx(
                      'w-full text-left px-3 py-2.5 rounded-lg transition-all border cursor-pointer',
                      selectedSymbol === symbol
                        ? 'bg-accent/10 border-accent/30 shadow-sm'
                        : 'bg-bg-card border-bg-border hover:border-accent/20 hover:bg-bg-hover'
                    )}
                  >
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-sm font-semibold text-text-primary truncate">
                        {symbol.split(':')[1] || symbol}
                      </span>
                      <button
                        onClick={(e) => { e.stopPropagation(); handleSimulate(symbol) }}
                        disabled={simulating}
                        className="text-[10px] text-accent bg-accent/10 hover:bg-accent/20 rounded px-2 py-0.5 transition-colors disabled:opacity-50"
                      >
                        {simulating && simulatingSymbol === symbol ? (
                          <span className="flex items-center gap-1">
                            <div className="w-2 h-2 border border-accent/30 border-t-accent rounded-full animate-spin" />
                            Running
                          </span>
                        ) : (
                          '▶ Simulate'
                        )}
                      </button>
                    </div>
                    <div className="flex items-center gap-2 text-[10px] text-text-muted">
                      <span>No data yet</span>
                    </div>
                  </div>
                )
              ))}
            </div>
          </div>
        </div>

        {/* Detail panels — right */}
        <div className="lg:col-span-3 space-y-4">
          {selectedSymbol ? (
            <>
              {/* Symbol header */}
              <div className="flex items-center gap-3">
                <h2 className="text-lg font-bold text-text-primary">{selectedSymbol}</h2>
                <button onClick={() => setDetailOpen(!detailOpen)}
                  className="text-text-muted hover:text-accent transition-colors">
                  {detailOpen ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                </button>
              </div>

              <AnimatePresence>
                {detailOpen && (
                  <motion.div
                    initial={{ opacity: 0, height: 0 }}
                    animate={{ opacity: 1, height: 'auto' }}
                    exit={{ opacity: 0, height: 0 }}
                    className="space-y-4"
                  >
                    {/* Order book + Flow side by side */}
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      {orderBook && <OrderBookPanel data={orderBook} />}
                      {flow && <FlowPanel data={flow} />}
                    </div>

                    {/* Features */}
                    {features && <FeaturesPanel data={features} />}
                  </motion.div>
                )}
              </AnimatePresence>

              {/* Signals */}
              <SignalList signals={signals ?? []} />
            </>
          ) : (
            <>
              {/* No symbol selected — show all signals */}
              {signals && signals.length > 0 ? (
                <SignalList signals={signals} />
              ) : (
                <div className="flex flex-col items-center justify-center h-64 text-center">
                  <BarChart3 size={48} className="text-text-muted mb-4 opacity-20" />
                  <p className="text-text-secondary text-sm">Select a symbol to see order book, flow & features</p>
                  <p className="text-text-muted text-xs mt-1">Or click Simulate to generate tick data</p>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  )
}
