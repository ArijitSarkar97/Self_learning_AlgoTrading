import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { motion } from 'framer-motion'
import { ScanSearch, ArrowUpDown } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { Header } from '../components/layout/Header'
import { SignalBadge } from '../components/common/SignalBadge'
import { PageLoader } from '../components/common/Loader'
import { fetchScanner } from '../api/endpoints'
import { useAppStore } from '../store'
import type { ScannerRow, SignalType } from '../types'
import clsx from 'clsx'

const INTERVALS = ['5m', '15m', '30m', '60m', '1d', '1w']

export function Scanner() {
  const [interval, setInterval] = useState('15m')
  const [sortKey, setSortKey] = useState<'confidence' | 'ticker'>('confidence')
  const [filterSignal, setFilterSignal] = useState<SignalType | 'ALL'>('ALL')
  const navigate = useNavigate()
  const { setSelectedTicker, setSelectedInterval } = useAppStore()

  const { data, isLoading, refetch, isFetching } = useQuery({
    queryKey: ['scanner', interval],
    queryFn: () => fetchScanner(interval),
    staleTime: 30_000,
  })

  const rows: ScannerRow[] = (data ?? [])
    .filter((r) => filterSignal === 'ALL' || r.signal === filterSignal)
    .sort((a, b) => sortKey === 'confidence' ? b.confidence - a.confidence : a.ticker.localeCompare(b.ticker))

  const handleRow = (ticker: string) => {
    setSelectedTicker(ticker)
    setSelectedInterval(interval)
    navigate('/analyze')
  }

  return (
    <div>
      <Header title="Scanner" subtitle="Full watchlist signal scan" onRefresh={() => refetch()} isRefreshing={isFetching} />

      {/* Controls */}
      <div className="flex flex-wrap items-center gap-3 mb-5">
        <div className="flex gap-1">
          {INTERVALS.map((iv) => (
            <button key={iv} onClick={() => setInterval(iv)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${interval === iv ? 'bg-accent text-bg-primary' : 'bg-bg-card border border-bg-border text-text-secondary hover:text-text-primary'}`}>
              {iv}
            </button>
          ))}
        </div>
        <div className="flex gap-1 ml-auto">
          {(['ALL', 'BUY', 'SELL', 'HOLD'] as const).map((f) => (
            <button key={f} onClick={() => setFilterSignal(f)}
              className={clsx('px-3 py-1.5 rounded-lg text-xs font-medium transition-all', {
                'bg-accent/20 text-accent border border-accent/30': filterSignal === f && f === 'ALL',
                'bg-buy/20 text-buy border border-buy/30': filterSignal === f && f === 'BUY',
                'bg-sell/20 text-sell border border-sell/30': filterSignal === f && f === 'SELL',
                'bg-hold/20 text-hold border border-hold/30': filterSignal === f && f === 'HOLD',
                'bg-bg-card border border-bg-border text-text-secondary hover:text-text-primary': filterSignal !== f,
              })}>
              {f}
            </button>
          ))}
        </div>
      </div>

      {isLoading ? <PageLoader /> : (
        <div className="bg-bg-card border border-bg-border rounded-xl overflow-hidden shadow-card">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-bg-border">
                {[
                  { key: 'ticker', label: 'Ticker' },
                  { key: 'signal', label: 'Signal' },
                  { key: 'confidence', label: 'Confidence' },
                  { key: 'entry', label: 'Entry' },
                  { key: 'sl', label: 'Stop Loss' },
                  { key: 'tp', label: 'Target' },
                ].map(({ key, label }) => (
                  <th key={key} className="px-4 py-3 text-left text-xs font-medium text-text-muted uppercase tracking-wider">
                    <button className="flex items-center gap-1 hover:text-text-secondary transition-colors"
                      onClick={() => key === 'ticker' ? setSortKey('ticker') : setSortKey('confidence')}>
                      {label}
                      {(key === 'ticker' || key === 'confidence') && <ArrowUpDown size={10} />}
                    </button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.length === 0 ? (
                <tr>
                  <td colSpan={6} className="text-center py-12 text-text-muted">
                    <ScanSearch size={32} className="mx-auto mb-2 opacity-40" />
                    <p>No data. Start the scanner to generate signals.</p>
                  </td>
                </tr>
              ) : rows.map((row, i) => (
                <motion.tr
                  key={row.ticker}
                  className="border-b border-bg-border/50 hover:bg-bg-hover cursor-pointer transition-colors"
                  initial={{ opacity: 0, x: -10 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: i * 0.04 }}
                  onClick={() => handleRow(row.ticker)}
                >
                  <td className="px-4 py-3 font-medium text-text-primary">{row.ticker}</td>
                  <td className="px-4 py-3"><SignalBadge signal={row.signal} size="sm" /></td>
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-2">
                      <div className="flex-1 h-1.5 bg-bg-hover rounded-full overflow-hidden max-w-[80px]">
                        <div className={clsx('h-full rounded-full', { 'bg-buy': row.signal === 'BUY', 'bg-sell': row.signal === 'SELL', 'bg-hold': row.signal === 'HOLD' })}
                          style={{ width: `${row.confidence * 100}%` }} />
                      </div>
                      <span className="font-mono text-xs text-text-secondary">{(row.confidence * 100).toFixed(0)}%</span>
                    </div>
                  </td>
                  <td className="px-4 py-3 font-mono text-text-primary">₹{row.entry_price?.toFixed(2)}</td>
                  <td className="px-4 py-3 font-mono text-sell">₹{row.stop_loss?.toFixed(2)}</td>
                  <td className="px-4 py-3 font-mono text-buy">₹{row.take_profit?.toFixed(2)}</td>
                </motion.tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
