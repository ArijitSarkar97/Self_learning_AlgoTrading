import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Wallet,
  TrendingUp,
  TrendingDown,
  Target,
  BarChart3,
  AlertTriangle,
  Play,
  Square,
  RotateCcw,
  X,
  Wifi,
  WifiOff,
  Zap,
  Activity,
} from 'lucide-react'
import { Header } from '../components/layout/Header'
import { MetricCard } from '../components/common/MetricCard'
import { PageLoader } from '../components/common/Loader'
import {
  fetchPaperPortfolio,
  togglePaperTrading,
  resetPaperPortfolio,
  updatePaperPrices,
  closePaperPosition,
  autoScanAndTrade,
  fetchDeltaStatus,
  startDelta,
  stopDelta,
  closeDeltaPosition,
} from '../api/endpoints'
import type { PaperPortfolioData } from '../api/endpoints'
import clsx from 'clsx'
import { useEffect, useRef, useState } from 'react'

/* ──────────────────────────── Equity Curve (canvas) ────────────────────── */

function EquityChart({ data, prefix = '₹' }: { data: { equity: number }[]; prefix?: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || data.length < 2) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const dpr = window.devicePixelRatio || 1
    const rect = canvas.getBoundingClientRect()
    canvas.width = rect.width * dpr
    canvas.height = rect.height * dpr
    ctx.scale(dpr, dpr)

    const w = rect.width
    const h = rect.height
    const pad = { top: 20, right: 16, bottom: 24, left: 60 }

    const equities = data.map((d) => d.equity)
    const minE = Math.min(...equities) * 0.999
    const maxE = Math.max(...equities) * 1.001
    const rangeE = maxE - minE || 1

    const toX = (i: number) => pad.left + (i / (data.length - 1)) * (w - pad.left - pad.right)
    const toY = (v: number) => pad.top + (1 - (v - minE) / rangeE) * (h - pad.top - pad.bottom)

    ctx.clearRect(0, 0, w, h)

    ctx.strokeStyle = 'rgba(255,255,255,0.06)'
    ctx.lineWidth = 1
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + (i / 4) * (h - pad.top - pad.bottom)
      ctx.beginPath()
      ctx.moveTo(pad.left, y)
      ctx.lineTo(w - pad.right, y)
      ctx.stroke()
      const val = maxE - (i / 4) * rangeE
      ctx.fillStyle = 'rgba(255,255,255,0.35)'
      ctx.font = '10px monospace'
      ctx.textAlign = 'right'
      ctx.fillText(prefix === '$' ? `$${(val / 1000).toFixed(1)}K` : `${(val / 100000).toFixed(1)}L`, pad.left - 6, y + 3)
    }

    const gradient = ctx.createLinearGradient(0, pad.top, 0, h - pad.bottom)
    const isUp = equities[equities.length - 1] >= equities[0]
    gradient.addColorStop(0, isUp ? 'rgba(16,185,129,0.25)' : 'rgba(239,68,68,0.25)')
    gradient.addColorStop(1, isUp ? 'rgba(16,185,129,0.0)' : 'rgba(239,68,68,0.0)')

    ctx.beginPath()
    ctx.moveTo(toX(0), toY(equities[0]))
    for (let i = 1; i < data.length; i++) ctx.lineTo(toX(i), toY(equities[i]))
    ctx.lineTo(toX(data.length - 1), h - pad.bottom)
    ctx.lineTo(toX(0), h - pad.bottom)
    ctx.closePath()
    ctx.fillStyle = gradient
    ctx.fill()

    ctx.beginPath()
    ctx.moveTo(toX(0), toY(equities[0]))
    for (let i = 1; i < data.length; i++) ctx.lineTo(toX(i), toY(equities[i]))
    ctx.strokeStyle = isUp ? '#10b981' : '#ef4444'
    ctx.lineWidth = 2
    ctx.stroke()

    ctx.setLineDash([4, 4])
    ctx.strokeStyle = 'rgba(255,255,255,0.15)'
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(pad.left, toY(equities[0]))
    ctx.lineTo(w - pad.right, toY(equities[0]))
    ctx.stroke()
    ctx.setLineDash([])
  }, [data, prefix])

  if (data.length < 2) {
    return (
      <div className="flex items-center justify-center h-48 text-text-muted text-sm">
        Equity curve will appear after trades are executed.
      </div>
    )
  }
  return <canvas ref={canvasRef} className="w-full h-48" />
}

/* ──────────────────────────── Tab Selector ──────────────────────────────── */

type TabId = 'stocks' | 'delta'

function TabBar({ active, onChange }: { active: TabId; onChange: (t: TabId) => void }) {
  const tabs: { id: TabId; label: string; icon: React.ReactNode }[] = [
    { id: 'stocks', label: 'Stocks / Commodities', icon: <BarChart3 size={14} /> },
    { id: 'delta', label: 'Delta Exchange (Crypto Derivatives)', icon: <Zap size={14} /> },
  ]

  return (
    <div className="flex gap-1 mb-6 p-1 bg-bg-card border border-bg-border rounded-xl w-fit">
      {tabs.map((tab) => (
        <button
          key={tab.id}
          onClick={() => onChange(tab.id)}
          className={clsx(
            'flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all',
            active === tab.id
              ? 'bg-accent text-bg-primary shadow-sm'
              : 'text-text-secondary hover:text-text-primary hover:bg-bg-hover'
          )}
        >
          {tab.icon}
          {tab.label}
        </button>
      ))}
    </div>
  )
}

/* ──────────────────────────── Stocks/Commodities Tab ─────────────────── */

function StocksCryptoTab() {
  const queryClient = useQueryClient()

  const { data, isLoading } = useQuery({
    queryKey: ['paper-portfolio'],
    queryFn: fetchPaperPortfolio,
    refetchInterval: 10_000,
    staleTime: 5_000,
  })

  const toggleMut = useMutation({
    mutationFn: togglePaperTrading,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['paper-portfolio'] }),
  })
  const resetMut = useMutation({
    mutationFn: () => resetPaperPortfolio(1000000),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['paper-portfolio'] }),
  })
  const updateMut = useMutation({
    mutationFn: updatePaperPrices,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['paper-portfolio'] }),
  })
  const closeMut = useMutation({
    mutationFn: closePaperPosition,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['paper-portfolio'] }),
  })

  const [scanMarket, setScanMarket] = useState('nse')
  const [scanResult, setScanResult] = useState<{ executed: number; signals_found: number } | null>(null)

  const scanMut = useMutation({
    mutationFn: () => autoScanAndTrade(scanMarket, '15m', 50000, 0.6),
    onSuccess: (data) => {
      queryClient.invalidateQueries({ queryKey: ['paper-portfolio'] })
      setScanResult(data)
      setTimeout(() => setScanResult(null), 8000)
    },
  })

  useEffect(() => {
    if (!data?.is_active || (data?.positions?.length ?? 0) === 0) return
    const id = setInterval(() => updateMut.mutate(), 15_000)
    return () => clearInterval(id)
  }, [data?.is_active, data?.positions?.length])

  if (isLoading) return <PageLoader />
  const portfolio = data as PaperPortfolioData

  return (
    <>
      <div className="flex items-center gap-3 mb-6">
        <button
          onClick={() => toggleMut.mutate()}
          disabled={toggleMut.isPending}
          className={clsx(
            'flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all',
            portfolio.is_active
              ? 'bg-sell/15 text-sell border border-sell/30 hover:bg-sell/25'
              : 'bg-buy/15 text-buy border border-buy/30 hover:bg-buy/25'
          )}
        >
          {portfolio.is_active ? <><Square size={14} /> Stop Trading</> : <><Play size={14} /> Start Trading</>}
        </button>
        <button
          onClick={() => resetMut.mutate()}
          disabled={resetMut.isPending}
          className="flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium border border-bg-border text-text-secondary hover:text-text-primary hover:border-accent/40 transition-all"
        >
          <RotateCcw size={14} /> Reset
        </button>
        {portfolio.is_active && (
          <span className="flex items-center gap-1.5 text-xs text-buy">
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full rounded-full bg-buy opacity-75 animate-ping" />
              <span className="relative inline-flex rounded-full h-2 w-2 bg-buy" />
            </span>
            Active
          </span>
        )}
      </div>

      {portfolio.is_active && (
        <div className="flex flex-wrap items-center gap-3 mb-6 p-4 bg-bg-card border border-accent/20 rounded-xl">
          <span className="text-xs text-text-secondary font-medium">Auto Scan:</span>
          <select
            value={scanMarket}
            onChange={(e) => setScanMarket(e.target.value)}
            className="bg-bg-primary border border-bg-border rounded-lg px-3 py-1.5 text-xs text-text-primary focus:outline-none focus:border-accent/50"
          >
            <option value="nse">NSE (Top 30)</option>
            <option value="commodity">Commodities</option>
            <option value="all">All Markets</option>
          </select>
          <button onClick={() => scanMut.mutate()} disabled={scanMut.isPending}
            className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-accent text-bg-primary text-xs font-semibold hover:bg-accent/90 transition-colors disabled:opacity-50">
            {scanMut.isPending ? 'Scanning...' : 'Scan & Trade'}
          </button>
          <button onClick={() => updateMut.mutate()} disabled={updateMut.isPending}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-bg-border text-text-secondary text-xs font-medium hover:text-text-primary transition-colors disabled:opacity-50">
            {updateMut.isPending ? 'Updating...' : 'Update Prices'}
          </button>
          {scanResult && (
            <motion.span initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }} className="text-xs text-accent font-medium">
              Found {scanResult.signals_found} signals, executed {scanResult.executed} trades
            </motion.span>
          )}
        </div>
      )}

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4 mb-6">
        <MetricCard title="Capital" value={`₹${(portfolio.capital / 100000).toFixed(1)}L`} icon={<Wallet size={18} />} />
        <MetricCard title="Available" value={`₹${(portfolio.available / 100000).toFixed(1)}L`} icon={<Wallet size={18} />} />
        <MetricCard title="Total P&L" icon={portfolio.total_pnl >= 0 ? <TrendingUp size={18} /> : <TrendingDown size={18} />} accent={portfolio.total_pnl >= 0 ? 'buy' : 'sell'}
          value={<span className={portfolio.total_pnl >= 0 ? 'text-buy' : 'text-sell'}>{portfolio.total_pnl >= 0 ? '+' : ''}₹{portfolio.total_pnl.toFixed(0)}</span>} />
        <MetricCard title="Win Rate" value={`${(portfolio.win_rate * 100).toFixed(1)}%`} subtitle={`${portfolio.wins}W / ${portfolio.losses}L`}
          icon={<Target size={18} />} accent={portfolio.win_rate >= 0.5 ? 'buy' : portfolio.total_trades > 0 ? 'sell' : 'default'} />
        <MetricCard title="Sharpe" value={portfolio.sharpe_ratio.toFixed(2)} icon={<BarChart3 size={18} />}
          accent={portfolio.sharpe_ratio >= 1 ? 'buy' : portfolio.sharpe_ratio > 0 ? 'hold' : 'sell'} />
        <MetricCard title="Max DD" value={`${portfolio.max_drawdown_pct.toFixed(2)}%`} icon={<AlertTriangle size={18} />}
          accent={portfolio.max_drawdown_pct > 5 ? 'sell' : 'default'} />
      </div>

      <Section title="Equity Curve" className="mb-5">
        <div className="p-4"><EquityChart data={portfolio.equity_curve} /></div>
      </Section>

      <PositionsTable positions={portfolio.positions} onClose={(t) => closeMut.mutate(t)} closePending={closeMut.isPending} prefix="₹" />

      <ClosedTradesTable trades={portfolio.closed_trades} totalTrades={portfolio.total_trades} prefix="₹" />

      {portfolio.positions.length === 0 && portfolio.closed_trades.length === 0 && (
        <div className="flex flex-col items-center justify-center h-48 text-center">
          <Wallet size={36} className="text-text-muted mb-3 opacity-40" />
          <p className="text-text-secondary">No paper trades yet.</p>
          <p className="text-xs text-text-muted mt-1">Start paper trading and signals will be auto-executed.</p>
        </div>
      )}
    </>
  )
}

/* ──────────────────────────── Delta Exchange Tab ───────────────────────── */

function DeltaExchangeTab() {
  const queryClient = useQueryClient()

  const { data: status, isLoading } = useQuery({
    queryKey: ['delta-status'],
    queryFn: fetchDeltaStatus,
    refetchInterval: 5_000,
    staleTime: 3_000,
  })

  const startMut = useMutation({
    mutationFn: startDelta,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['delta-status'] }),
  })
  const stopMut = useMutation({
    mutationFn: stopDelta,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['delta-status'] }),
  })
  const closeMut = useMutation({
    mutationFn: closeDeltaPosition,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['delta-status'] }),
  })

  if (isLoading) return <PageLoader />
  if (!status) return null

  const { portfolio, snapshot } = status
  const totalPnl = (snapshot.unrealized_pnl + snapshot.realized_pnl)

  return (
    <>
      {/* Controls */}
      <div className="flex items-center gap-3 mb-6">
        {status.running ? (
          <button onClick={() => stopMut.mutate()} disabled={stopMut.isPending}
            className="flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium bg-sell/15 text-sell border border-sell/30 hover:bg-sell/25 transition-all">
            <Square size={14} /> Stop System
          </button>
        ) : (
          <button onClick={() => startMut.mutate()} disabled={startMut.isPending}
            className="flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium bg-buy/15 text-buy border border-buy/30 hover:bg-buy/25 transition-all">
            <Play size={14} /> {startMut.isPending ? 'Starting...' : 'Start System'}
          </button>
        )}

        <div className="flex items-center gap-1.5">
          {status.connected ? <Wifi size={14} className="text-buy" /> : <WifiOff size={14} className="text-sell" />}
          <span className={clsx('text-xs font-medium', status.connected ? 'text-buy' : 'text-sell')}>
            {status.connected ? 'CONNECTED' : 'DISCONNECTED'}
          </span>
        </div>

        {status.running && (
          <span className="flex items-center gap-1.5 text-xs text-buy">
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full rounded-full bg-buy opacity-75 animate-ping" />
              <span className="relative inline-flex rounded-full h-2 w-2 bg-buy" />
            </span>
            Live
          </span>
        )}
      </div>

      {/* Live Stats Bar */}
      <div className="flex flex-wrap items-center gap-4 mb-6 p-4 bg-bg-card border border-bg-border rounded-xl">
        <div className="flex items-center gap-2">
          <Activity size={14} className="text-accent" />
          <span className="text-xs text-text-muted">Symbols:</span>
          <div className="flex gap-2">
            {status.symbols.map((sym) => (
              <span key={sym} className="text-xs font-mono font-medium text-text-primary bg-bg-hover px-2 py-0.5 rounded">
                {sym}
                {status.prices[sym] ? (
                  <span className="text-accent ml-1">${status.prices[sym].toLocaleString(undefined, { maximumFractionDigits: 2 })}</span>
                ) : null}
              </span>
            ))}
          </div>
        </div>
        <span className="text-[10px] text-text-muted">
          Ticks: {status.tick_stats.total.toLocaleString()} | OB: {status.orderbook_updates.toLocaleString()} | Signals: {status.signals_generated}
        </span>
      </div>

      {/* Metrics */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4 mb-6">
        <MetricCard title="Capital" value={`$${(snapshot.capital / 1000).toFixed(1)}K`} icon={<Wallet size={18} />} />
        <MetricCard title="Available" value={`$${(snapshot.available / 1000).toFixed(1)}K`} icon={<Wallet size={18} />} />
        <MetricCard title="Total P&L" icon={totalPnl >= 0 ? <TrendingUp size={18} /> : <TrendingDown size={18} />}
          accent={totalPnl >= 0 ? 'buy' : 'sell'}
          value={<span className={totalPnl >= 0 ? 'text-buy' : 'text-sell'}>{totalPnl >= 0 ? '+' : ''}${totalPnl.toFixed(2)}</span>} />
        <MetricCard title="Win Rate" value={`${(snapshot.win_rate * 100).toFixed(1)}%`}
          subtitle={`${snapshot.closed_trades} trades`}
          icon={<Target size={18} />} accent={snapshot.win_rate >= 0.5 ? 'buy' : snapshot.closed_trades > 0 ? 'sell' : 'default'} />
        <MetricCard title="Sharpe" value={snapshot.sharpe.toFixed(2)} icon={<BarChart3 size={18} />}
          accent={snapshot.sharpe >= 1 ? 'buy' : snapshot.sharpe > 0 ? 'hold' : 'sell'} />
        <MetricCard title="Max DD" value={`${snapshot.max_drawdown_pct.toFixed(2)}%`}
          icon={<AlertTriangle size={18} />} accent={snapshot.max_drawdown_pct > 5 ? 'sell' : 'default'} />
      </div>

      {/* Equity Curve */}
      <Section title="Equity Curve" className="mb-5">
        <div className="p-4"><EquityChart data={portfolio.equity_curve} prefix="$" /></div>
      </Section>

      {/* Delta Open Positions */}
      {portfolio.open_trades.length > 0 && (
        <Section title={`Open Positions (${portfolio.open_trades.length})`} className="mb-5">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-bg-border text-xs text-text-muted uppercase">
                {['Symbol', 'Side', 'Qty', 'Entry', 'Current', 'SL', 'TP', 'P&L', 'P&L%', 'Reason', ''].map((h) => (
                  <th key={h} className="px-4 py-3 text-left font-medium tracking-wider">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {portfolio.open_trades.map((t, i) => (
                <motion.tr key={t.id} className="border-b border-bg-border/50 hover:bg-bg-hover transition-colors"
                  initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: i * 0.05 }}>
                  <td className="px-4 py-3 font-medium text-text-primary">{t.symbol}</td>
                  <td className="px-4 py-3">
                    <span className={clsx('text-xs font-medium px-2 py-0.5 rounded', t.side === 'buy' ? 'text-buy bg-buy/10' : 'text-sell bg-sell/10')}>
                      {t.side.toUpperCase()}
                    </span>
                  </td>
                  <td className="px-4 py-3 font-mono">{t.quantity.toFixed(4)}</td>
                  <td className="px-4 py-3 font-mono">${t.entry_price.toFixed(2)}</td>
                  <td className="px-4 py-3 font-mono">${t.current_price.toFixed(2)}</td>
                  <td className="px-4 py-3 font-mono text-text-muted">${t.stop_loss.toFixed(2)}</td>
                  <td className="px-4 py-3 font-mono text-text-muted">${t.take_profit.toFixed(2)}</td>
                  <td className={clsx('px-4 py-3 font-mono font-medium', t.pnl >= 0 ? 'text-buy' : 'text-sell')}>
                    {t.pnl >= 0 ? '+' : ''}${t.pnl.toFixed(2)}
                  </td>
                  <td className={clsx('px-4 py-3 font-mono', t.pnl_pct >= 0 ? 'text-buy' : 'text-sell')}>
                    {t.pnl_pct >= 0 ? '+' : ''}{t.pnl_pct.toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 text-[10px] text-text-muted max-w-[120px] truncate" title={t.signal_reason}>{t.signal_reason}</td>
                  <td className="px-4 py-3">
                    <button onClick={() => closeMut.mutate(t.symbol)} disabled={closeMut.isPending}
                      className="p-1.5 rounded-lg text-text-muted hover:text-sell hover:bg-sell/10 transition-all" title="Close position">
                      <X size={14} />
                    </button>
                  </td>
                </motion.tr>
              ))}
            </tbody>
          </table>
        </Section>
      )}

      {/* Delta Closed Trades */}
      {portfolio.closed_trades.length > 0 && (
        <Section title={`Closed Trades (${snapshot.closed_trades} total)`}>
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-bg-border text-xs text-text-muted uppercase">
                {['Symbol', 'Side', 'Qty', 'Entry', 'Exit', 'P&L', 'P&L%', 'Fees', 'Status', 'Reason'].map((h) => (
                  <th key={h} className="px-4 py-3 text-left font-medium tracking-wider">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {[...portfolio.closed_trades].reverse().map((t, i) => (
                <motion.tr key={t.id} className="border-b border-bg-border/50 hover:bg-bg-hover transition-colors"
                  initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: i * 0.03 }}>
                  <td className="px-4 py-3 font-medium text-text-primary">{t.symbol}</td>
                  <td className="px-4 py-3">
                    <span className={clsx('text-xs font-medium px-2 py-0.5 rounded', t.side === 'buy' ? 'text-buy bg-buy/10' : 'text-sell bg-sell/10')}>
                      {t.side.toUpperCase()}
                    </span>
                  </td>
                  <td className="px-4 py-3 font-mono">{t.quantity.toFixed(4)}</td>
                  <td className="px-4 py-3 font-mono">${t.entry_price.toFixed(2)}</td>
                  <td className="px-4 py-3 font-mono">${t.exit_price.toFixed(2)}</td>
                  <td className={clsx('px-4 py-3 font-mono font-medium', t.pnl >= 0 ? 'text-buy' : 'text-sell')}>
                    {t.pnl >= 0 ? '+' : ''}${t.pnl.toFixed(2)}
                  </td>
                  <td className={clsx('px-4 py-3 font-mono', t.pnl_pct >= 0 ? 'text-buy' : 'text-sell')}>
                    {t.pnl_pct >= 0 ? '+' : ''}{t.pnl_pct.toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 font-mono text-text-muted">${t.fees.toFixed(4)}</td>
                  <td className="px-4 py-3">
                    <span className={clsx('text-xs font-medium px-2 py-0.5 rounded',
                      t.status === 'WIN' ? 'text-buy bg-buy/10' : t.status === 'LOSS' ? 'text-sell bg-sell/10' : 'text-text-muted bg-bg-hover')}>
                      {t.status}
                    </span>
                  </td>
                  <td className="px-4 py-3 text-[10px] text-text-muted max-w-[120px] truncate" title={t.signal_reason}>{t.signal_reason}</td>
                </motion.tr>
              ))}
            </tbody>
          </table>
        </Section>
      )}

      {portfolio.open_trades.length === 0 && portfolio.closed_trades.length === 0 && (
        <div className="flex flex-col items-center justify-center h-48 text-center">
          <Zap size={36} className="text-text-muted mb-3 opacity-40" />
          <p className="text-text-secondary">No Delta trades yet.</p>
          <p className="text-xs text-text-muted mt-1">
            Start the system to connect to Delta Exchange and begin paper trading crypto derivatives.
          </p>
        </div>
      )}
    </>
  )
}

/* ──────────────────────────── Shared Tables ─────────────────────────────── */

function PositionsTable({ positions, onClose, closePending, prefix }: {
  positions: { ticker: string; side: string; quantity: number; entry_price: number; current_price: number; sl: number; tp: number; pnl: number; pnl_pct: number }[]
  onClose: (ticker: string) => void; closePending: boolean; prefix: string
}) {
  if (positions.length === 0) return null
  return (
    <Section title={`Open Positions (${positions.length})`} className="mb-5">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-bg-border text-xs text-text-muted uppercase">
            {['Ticker', 'Side', 'Qty', 'Entry', 'Current', 'SL', 'TP', 'P&L', 'P&L%', ''].map((h) => (
              <th key={h} className="px-4 py-3 text-left font-medium tracking-wider">{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {positions.map((p, i) => (
            <motion.tr key={p.ticker} className="border-b border-bg-border/50 hover:bg-bg-hover transition-colors"
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: i * 0.05 }}>
              <td className="px-4 py-3 font-medium text-text-primary">{p.ticker}</td>
              <td className="px-4 py-3">
                <span className={clsx('text-xs font-medium px-2 py-0.5 rounded', p.side === 'BUY' ? 'text-buy bg-buy/10' : 'text-sell bg-sell/10')}>{p.side}</span>
              </td>
              <td className="px-4 py-3 font-mono">{p.quantity}</td>
              <td className="px-4 py-3 font-mono">{prefix}{p.entry_price.toFixed(2)}</td>
              <td className="px-4 py-3 font-mono">{prefix}{p.current_price.toFixed(2)}</td>
              <td className="px-4 py-3 font-mono text-text-muted">{prefix}{p.sl.toFixed(2)}</td>
              <td className="px-4 py-3 font-mono text-text-muted">{prefix}{p.tp.toFixed(2)}</td>
              <td className={clsx('px-4 py-3 font-mono font-medium', p.pnl >= 0 ? 'text-buy' : 'text-sell')}>
                {p.pnl >= 0 ? '+' : ''}{prefix}{p.pnl.toFixed(0)}
              </td>
              <td className={clsx('px-4 py-3 font-mono', p.pnl_pct >= 0 ? 'text-buy' : 'text-sell')}>
                {p.pnl_pct >= 0 ? '+' : ''}{p.pnl_pct.toFixed(2)}%
              </td>
              <td className="px-4 py-3">
                <button onClick={() => onClose(p.ticker)} disabled={closePending}
                  className="p-1.5 rounded-lg text-text-muted hover:text-sell hover:bg-sell/10 transition-all" title="Close position">
                  <X size={14} />
                </button>
              </td>
            </motion.tr>
          ))}
        </tbody>
      </table>
    </Section>
  )
}

function ClosedTradesTable({ trades, totalTrades, prefix }: {
  trades: { ticker: string; side: string; quantity: number; entry_price: number; current_price: number; pnl: number; pnl_pct: number; status: string; entry_time: string }[]
  totalTrades: number; prefix: string
}) {
  if (trades.length === 0) return null
  return (
    <Section title={`Closed Trades (${totalTrades} total)`}>
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-bg-border text-xs text-text-muted uppercase">
            {['Ticker', 'Side', 'Qty', 'Entry', 'Exit', 'P&L', 'P&L%', 'Status', 'Time'].map((h) => (
              <th key={h} className="px-4 py-3 text-left font-medium tracking-wider">{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {[...trades].reverse().map((p, i) => (
            <motion.tr key={`${p.ticker}-${p.entry_time}-${i}`} className="border-b border-bg-border/50 hover:bg-bg-hover transition-colors"
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: i * 0.03 }}>
              <td className="px-4 py-3 font-medium text-text-primary">{p.ticker}</td>
              <td className="px-4 py-3">
                <span className={clsx('text-xs font-medium px-2 py-0.5 rounded', p.side === 'BUY' ? 'text-buy bg-buy/10' : 'text-sell bg-sell/10')}>{p.side}</span>
              </td>
              <td className="px-4 py-3 font-mono">{p.quantity}</td>
              <td className="px-4 py-3 font-mono">{prefix}{p.entry_price.toFixed(2)}</td>
              <td className="px-4 py-3 font-mono">{prefix}{p.current_price.toFixed(2)}</td>
              <td className={clsx('px-4 py-3 font-mono font-medium', p.pnl >= 0 ? 'text-buy' : 'text-sell')}>
                {p.pnl >= 0 ? '+' : ''}{prefix}{p.pnl.toFixed(0)}
              </td>
              <td className={clsx('px-4 py-3 font-mono', p.pnl_pct >= 0 ? 'text-buy' : 'text-sell')}>
                {p.pnl_pct >= 0 ? '+' : ''}{p.pnl_pct.toFixed(2)}%
              </td>
              <td className="px-4 py-3">
                <span className={clsx('text-xs font-medium px-2 py-0.5 rounded',
                  p.status === 'WIN' ? 'text-buy bg-buy/10' : p.status === 'LOSS' ? 'text-sell bg-sell/10' : 'text-text-muted bg-bg-hover')}>{p.status}</span>
              </td>
              <td className="px-4 py-3 text-xs text-text-muted font-mono">
                {p.entry_time ? new Date(p.entry_time).toLocaleString('en-IN', { hour: '2-digit', minute: '2-digit', day: '2-digit', month: 'short' }) : '-'}
              </td>
            </motion.tr>
          ))}
        </tbody>
      </table>
    </Section>
  )
}

/* ──────────────────────────── Main Page ────────────────────────────────── */

export function PaperTrading() {
  const [activeTab, setActiveTab] = useState<TabId>('stocks')

  return (
    <div>
      <Header title="Paper Trading" subtitle="Virtual portfolio — stocks, commodities & Delta Exchange crypto derivatives" />
      <TabBar active={activeTab} onChange={setActiveTab} />
      <AnimatePresence mode="wait">
        <motion.div
          key={activeTab}
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -10 }}
          transition={{ duration: 0.2 }}
        >
          {activeTab === 'stocks' ? <StocksCryptoTab /> : <DeltaExchangeTab />}
        </motion.div>
      </AnimatePresence>
    </div>
  )
}

/* ──────────────────────────── Section wrapper ──────────────────────────── */

function Section({ title, children, className }: { title: string; children: React.ReactNode; className?: string }) {
  return (
    <div className={clsx('bg-bg-card border border-bg-border rounded-xl overflow-hidden shadow-card', className)}>
      <div className="px-4 py-3 border-b border-bg-border">
        <p className="text-sm font-semibold text-text-primary">{title}</p>
      </div>
      {children}
    </div>
  )
}
