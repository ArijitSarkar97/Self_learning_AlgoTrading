import { useState, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { motion, AnimatePresence } from 'framer-motion'
import {
  FlaskConical, Play, TrendingUp, TrendingDown, BarChart3,
  ChevronDown, ChevronUp, Trophy, Target, Activity,
} from 'lucide-react'
import { Header } from '../components/layout/Header'
import {
  fetchStrategies, runExperiment, fetchTickers,
  type StrategyListItem, type ExperimentStrategyResult,
} from '../api/endpoints'
import clsx from 'clsx'

const INTERVALS = [
  { value: '5m', label: '5 min' },
  { value: '15m', label: '15 min' },
  { value: '30m', label: '30 min' },
  { value: '1h', label: '1 hour' },
  { value: '1d', label: 'Daily' },
  { value: '1w', label: 'Weekly' },
]

function MetricCard({ label, value, suffix, good }: {
  label: string; value: string | number; suffix?: string; good?: boolean
}) {
  return (
    <div className="text-center">
      <p className="text-[10px] text-text-muted uppercase tracking-wider mb-0.5">{label}</p>
      <p className={clsx('text-sm font-mono font-semibold',
        good === undefined ? 'text-text-primary' : good ? 'text-buy' : 'text-sell'
      )}>
        {value}{suffix}
      </p>
    </div>
  )
}

function StrategyResultCard({ result, rank }: { result: ExperimentStrategyResult; rank: number }) {
  const [expanded, setExpanded] = useState(false)
  const isTop = rank === 1

  return (
    <motion.div
      className={clsx(
        'bg-bg-card border rounded-xl overflow-hidden shadow-card',
        isTop ? 'border-accent/40 ring-1 ring-accent/20' : 'border-bg-border'
      )}
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: rank * 0.05 }}
    >
      <div className="p-4">
        {/* Header */}
        <div className="flex items-start justify-between mb-3">
          <div className="flex items-center gap-2.5">
            <div className={clsx(
              'w-7 h-7 rounded-lg flex items-center justify-center text-xs font-bold',
              isTop ? 'bg-accent/20 text-accent' : 'bg-bg-hover text-text-muted'
            )}>
              #{rank}
            </div>
            <div>
              <p className="font-semibold text-text-primary text-sm">{result.name}</p>
              <p className="text-[11px] text-text-muted">{result.description}</p>
            </div>
          </div>
          {isTop && (
            <div className="flex items-center gap-1 bg-hold/15 border border-hold/30 rounded-full px-2 py-0.5">
              <Trophy size={10} className="text-hold" />
              <span className="text-[10px] text-hold font-medium">Best</span>
            </div>
          )}
        </div>

        {/* Metrics grid */}
        <div className="grid grid-cols-5 gap-2 bg-bg-primary/50 rounded-lg p-2.5">
          <MetricCard label="Win Rate" value={`${(result.win_rate * 100).toFixed(0)}`} suffix="%" good={result.win_rate > 0.5} />
          <MetricCard label="Return" value={result.total_return_pct.toFixed(1)} suffix="%" good={result.total_return_pct > 0} />
          <MetricCard label="P.Factor" value={result.profit_factor.toFixed(2)} good={result.profit_factor > 1.5} />
          <MetricCard label="Trades" value={result.total_trades} />
          <MetricCard label="Max DD" value={`${(result.max_drawdown_pct ?? 0).toFixed(1)}`} suffix="%" good={(result.max_drawdown_pct ?? 0) < 10} />
        </div>

        {/* Score bar */}
        <div className="mt-3 flex items-center gap-2">
          <span className="text-[10px] text-text-muted">Score</span>
          <div className="flex-1 h-1.5 bg-bg-primary rounded-full overflow-hidden">
            <div
              className={clsx('h-full rounded-full', result.score > 0 ? 'bg-accent' : 'bg-sell/50')}
              style={{ width: `${Math.max(0, Math.min(100, (result.score / 5) * 100))}%` }}
            />
          </div>
          <span className="text-xs font-mono text-text-secondary">{result.score.toFixed(2)}</span>
        </div>

        {/* Signal summary */}
        <button
          onClick={() => setExpanded(!expanded)}
          className="mt-2.5 flex items-center gap-1 text-[11px] text-text-muted hover:text-accent transition-colors"
        >
          <Activity size={11} />
          {result.markers.length} signals
          {expanded ? <ChevronUp size={11} /> : <ChevronDown size={11} />}
        </button>
      </div>

      <AnimatePresence>
        {expanded && (
          <motion.div
            initial={{ height: 0 }} animate={{ height: 'auto' }} exit={{ height: 0 }}
            className="overflow-hidden"
          >
            <div className="px-4 pb-3 border-t border-bg-border/50 pt-2.5">
              <div className="flex gap-3 mb-2">
                <span className="text-[10px] text-buy flex items-center gap-1">
                  <TrendingUp size={10} /> {result.markers.filter(m => m.signal === 'BUY').length} BUY
                </span>
                <span className="text-[10px] text-sell flex items-center gap-1">
                  <TrendingDown size={10} /> {result.markers.filter(m => m.signal === 'SELL').length} SELL
                </span>
              </div>
              <div className="max-h-32 overflow-y-auto space-y-1">
                {result.markers.slice(-10).map((m, i) => (
                  <div key={i} className="flex items-center justify-between text-[10px]">
                    <span className={clsx('font-medium', m.signal === 'BUY' ? 'text-buy' : 'text-sell')}>
                      {m.signal}
                    </span>
                    <span className="text-text-muted font-mono">
                      {new Date(m.time * 1000).toLocaleDateString()}
                    </span>
                    <span className="text-text-secondary font-mono">{m.price.toFixed(2)}</span>
                  </div>
                ))}
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  )
}

export function Experiments() {
  const [ticker, setTicker] = useState('RELIANCE.NS')
  const [interval, setInterval] = useState('15m')
  const [selectedKeys, setSelectedKeys] = useState<string[]>([])
  const [expandedCat, setExpandedCat] = useState<string | null>(null)
  const [running, setRunning] = useState(false)
  const [results, setResults] = useState<ExperimentStrategyResult[] | null>(null)
  const [tickerSearch, setTickerSearch] = useState('')
  const [tickerOpen, setTickerOpen] = useState(false)

  const { data: tickers } = useQuery({
    queryKey: ['tickers'],
    queryFn: fetchTickers,
    staleTime: Infinity,
  })

  const { data: strategies, isLoading: loadingStrats } = useQuery({
    queryKey: ['strategies'],
    queryFn: fetchStrategies,
    staleTime: Infinity,
  })

  const filteredTickers = useMemo(() => {
    if (!tickers) return []
    if (!tickerSearch) return tickers
    const q = tickerSearch.toUpperCase()
    return tickers.filter(t => t.toUpperCase().includes(q))
  }, [tickers, tickerSearch])

  const grouped = useMemo(() => {
    if (!strategies) return {}
    const g: Record<string, StrategyListItem[]> = {}
    for (const s of strategies) {
      ;(g[s.category] ??= []).push(s)
    }
    return g
  }, [strategies])

  const toggleKey = (key: string) => {
    setSelectedKeys(prev =>
      prev.includes(key) ? prev.filter(k => k !== key) : [...prev, key]
    )
  }

  const selectCategory = (cat: string) => {
    const catKeys = grouped[cat]?.map(s => s.key) ?? []
    const allSelected = catKeys.every(k => selectedKeys.includes(k))
    if (allSelected) {
      setSelectedKeys(prev => prev.filter(k => !catKeys.includes(k)))
    } else {
      setSelectedKeys(prev => [...new Set([...prev, ...catKeys])])
    }
  }

  const handleRun = async () => {
    if (selectedKeys.length === 0) return
    setRunning(true)
    setResults(null)
    try {
      const resp = await runExperiment(ticker, interval, selectedKeys)
      // Sort by score descending
      const sorted = [...resp.strategies].sort((a, b) => b.score - a.score)
      setResults(sorted)
    } catch (e) {
      console.error('Experiment failed:', e)
    } finally {
      setRunning(false)
    }
  }

  return (
    <div>
      <Header title="Experiment" subtitle="Compare strategies on any symbol to find the best performer" />

      {/* Controls */}
      <div className="flex flex-wrap items-end gap-3 mb-5">
        {/* Symbol — searchable */}
        <div className="relative">
          <label className="text-[10px] text-text-muted uppercase tracking-wider mb-1 block">Symbol</label>
          <div className="relative">
            <input
              type="text"
              value={tickerOpen ? tickerSearch : ticker}
              onChange={e => { setTickerSearch(e.target.value); setTickerOpen(true) }}
              onFocus={() => { setTickerOpen(true); setTickerSearch('') }}
              onBlur={() => setTimeout(() => setTickerOpen(false), 200)}
              placeholder="Search symbol..."
              className="bg-bg-card border border-bg-border text-text-primary rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-accent/50 w-48"
            />
            {tickerOpen && filteredTickers.length > 0 && (
              <div className="absolute z-50 top-full mt-1 w-48 max-h-60 overflow-y-auto bg-bg-card border border-bg-border rounded-lg shadow-xl">
                {filteredTickers.map(t => (
                  <button key={t}
                    onMouseDown={e => e.preventDefault()}
                    onClick={() => { setTicker(t); setTickerOpen(false); setTickerSearch('') }}
                    className={clsx(
                      'w-full text-left px-3 py-1.5 text-sm hover:bg-bg-hover transition-colors',
                      t === ticker ? 'text-accent bg-accent/10' : 'text-text-secondary'
                    )}>
                    {t}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Interval */}
        <div>
          <label className="text-[10px] text-text-muted uppercase tracking-wider mb-1 block">Timeframe</label>
          <select value={interval} onChange={e => setInterval(e.target.value)}
            className="bg-bg-card border border-bg-border text-text-primary rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-accent/50">
            {INTERVALS.map(i => <option key={i.value} value={i.value}>{i.label}</option>)}
          </select>
        </div>

        {/* Run button */}
        <button onClick={handleRun}
          disabled={running || selectedKeys.length === 0}
          className="flex items-center gap-2 px-5 py-2 rounded-lg bg-accent/15 border border-accent/30 text-accent text-sm font-medium hover:bg-accent/25 disabled:opacity-50 transition-all">
          {running ? (
            <div className="w-3.5 h-3.5 border-2 border-accent/30 border-t-accent rounded-full animate-spin" />
          ) : (
            <Play size={14} />
          )}
          {running ? 'Running...' : `Run Experiment (${selectedKeys.length})`}
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {/* Strategy picker */}
        <div className="lg:col-span-1">
          <div className="bg-bg-card border border-bg-border rounded-xl p-4 shadow-card sticky top-4">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-semibold text-text-primary flex items-center gap-2">
                <Target size={14} className="text-accent" />
                Select Strategies
              </h3>
              <span className="text-[10px] bg-accent/15 text-accent rounded-full px-2 py-0.5 font-medium">
                {selectedKeys.length} selected
              </span>
            </div>

            {loadingStrats ? (
              <div className="flex justify-center py-8">
                <div className="w-5 h-5 border-2 border-accent/30 border-t-accent rounded-full animate-spin" />
              </div>
            ) : (
              <div className="space-y-1.5 max-h-[calc(100vh-280px)] overflow-y-auto pr-1">
                {Object.entries(grouped).map(([cat, strats]) => {
                  const catKeys = strats.map(s => s.key)
                  const allSelected = catKeys.every(k => selectedKeys.includes(k))
                  const someSelected = catKeys.some(k => selectedKeys.includes(k))
                  const isOpen = expandedCat === cat

                  return (
                    <div key={cat} className="border border-bg-border/50 rounded-lg overflow-hidden">
                      <div className="flex items-center gap-2 px-3 py-2 bg-bg-primary/50 cursor-pointer hover:bg-bg-hover/50"
                        onClick={() => setExpandedCat(isOpen ? null : cat)}>
                        <input type="checkbox" checked={allSelected}
                          ref={el => { if (el) el.indeterminate = someSelected && !allSelected }}
                          onChange={() => selectCategory(cat)}
                          onClick={e => e.stopPropagation()}
                          className="rounded border-bg-border text-accent focus:ring-accent/30 w-3.5 h-3.5" />
                        <span className="text-xs font-medium text-text-primary flex-1">{cat}</span>
                        <span className="text-[10px] text-text-muted">{strats.length}</span>
                        {isOpen ? <ChevronUp size={12} className="text-text-muted" /> : <ChevronDown size={12} className="text-text-muted" />}
                      </div>

                      <AnimatePresence>
                        {isOpen && (
                          <motion.div initial={{ height: 0 }} animate={{ height: 'auto' }} exit={{ height: 0 }} className="overflow-hidden">
                            <div className="px-2 py-1.5 space-y-0.5">
                              {strats.map(s => (
                                <label key={s.key}
                                  className={clsx(
                                    'flex items-center gap-2 px-2 py-1.5 rounded cursor-pointer transition-colors text-xs',
                                    selectedKeys.includes(s.key) ? 'bg-accent/10 text-accent' : 'text-text-secondary hover:bg-bg-hover/50'
                                  )}>
                                  <input type="checkbox" checked={selectedKeys.includes(s.key)}
                                    onChange={() => toggleKey(s.key)}
                                    className="rounded border-bg-border text-accent focus:ring-accent/30 w-3 h-3" />
                                  <span className="flex-1">{s.name}</span>
                                </label>
                              ))}
                            </div>
                          </motion.div>
                        )}
                      </AnimatePresence>
                    </div>
                  )
                })}
              </div>
            )}
          </div>
        </div>

        {/* Results */}
        <div className="lg:col-span-2">
          {running && (
            <div className="flex flex-col items-center justify-center h-64">
              <div className="w-10 h-10 border-3 border-accent/20 border-t-accent rounded-full animate-spin mb-4" />
              <p className="text-text-secondary text-sm">Running {selectedKeys.length} strategies on {ticker}...</p>
              <p className="text-text-muted text-xs mt-1">Backtesting and generating signals</p>
            </div>
          )}

          {!running && results && results.length > 0 && (
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-text-primary flex items-center gap-2">
                  <BarChart3 size={14} className="text-accent" />
                  Results — {ticker} ({INTERVALS.find(i => i.value === interval)?.label})
                </h3>
                <span className="text-[10px] text-text-muted">{results.length} strategies ranked</span>
              </div>
              {results.map((r, i) => (
                <StrategyResultCard key={r.key} result={r} rank={i + 1} />
              ))}
            </div>
          )}

          {!running && results && results.length === 0 && (
            <div className="flex flex-col items-center justify-center h-48 text-center">
              <BarChart3 size={36} className="text-text-muted mb-3 opacity-40" />
              <p className="text-text-secondary">No results — strategies may need more data.</p>
            </div>
          )}

          {!running && !results && (
            <div className="flex flex-col items-center justify-center h-64 text-center">
              <FlaskConical size={48} className="text-text-muted mb-4 opacity-30" />
              <p className="text-text-secondary text-sm">Select strategies and click Run Experiment</p>
              <p className="text-text-muted text-xs mt-1">Compare which strategy works best for your chosen symbol and timeframe</p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
