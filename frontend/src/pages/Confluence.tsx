import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { motion } from 'framer-motion'
import { Layers, TrendingUp, TrendingDown, Minus, Search } from 'lucide-react'
import { Header } from '../components/layout/Header'
import { MetricCard } from '../components/common/MetricCard'
import { PageLoader } from '../components/common/Loader'
import { fetchConfluence, scanConfluence, fetchTickers } from '../api/endpoints'
import type { ConfluenceResult } from '../api/endpoints'
import clsx from 'clsx'

const levelColors: Record<string, string> = {
  STRONG_BUY: 'bg-buy/20 text-buy border-buy/30',
  BUY: 'bg-buy/10 text-buy border-buy/20',
  STRONG_SELL: 'bg-sell/20 text-sell border-sell/30',
  SELL: 'bg-sell/10 text-sell border-sell/20',
  MIXED: 'bg-hold/10 text-hold border-hold/20',
  NEUTRAL: 'bg-bg-hover text-text-muted border-bg-border',
}

const signalIcon = (sig: string) => {
  if (sig === 'BUY') return <TrendingUp size={12} className="text-buy" />
  if (sig === 'SELL') return <TrendingDown size={12} className="text-sell" />
  return <Minus size={12} className="text-text-muted" />
}

function ConfluenceCard({ data }: { data: ConfluenceResult }) {
  const color = levelColors[data.confluence_level] || levelColors.NEUTRAL
  return (
    <motion.div
      className={clsx('border rounded-xl p-4', color)}
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
    >
      <div className="flex items-center justify-between mb-3">
        <span className="font-semibold text-sm">{data.ticker.replace('.NS', '')}</span>
        <span className="text-xs font-bold px-2 py-0.5 rounded bg-black/10">{data.confluence_level}</span>
      </div>

      <div className="flex items-center gap-1 mb-3">
        <div className="flex-1 h-2 bg-black/10 rounded-full overflow-hidden">
          <div
            className={clsx('h-full rounded-full', data.confluence_score > 0 ? 'bg-buy' : data.confluence_score < 0 ? 'bg-sell' : 'bg-text-muted')}
            style={{ width: `${data.confluence_pct}%` }}
          />
        </div>
        <span className="text-xs font-mono ml-2">{data.confluence_pct}%</span>
      </div>

      <div className="space-y-1.5">
        {Object.entries(data.timeframes).map(([tf, result]) => (
          <div key={tf} className="flex items-center justify-between text-xs">
            <span className="font-mono text-text-muted uppercase">{tf}</span>
            <div className="flex items-center gap-1.5">
              {signalIcon(result.signal)}
              <span className="font-medium">{result.signal}</span>
              <span className="text-text-muted font-mono">({(result.strength * 100).toFixed(0)}%)</span>
            </div>
          </div>
        ))}
      </div>
    </motion.div>
  )
}

export function Confluence() {
  const [selectedTicker, setSelectedTicker] = useState('')

  const { data: tickerList } = useQuery({
    queryKey: ['tickers'],
    queryFn: fetchTickers,
    staleTime: 300_000,
  })

  const { data: scanData, isLoading: scanLoading, refetch, isFetching } = useQuery({
    queryKey: ['confluence-scan'],
    queryFn: scanConfluence,
    staleTime: 60_000,
  })

  const { data: singleData, isLoading: singleLoading } = useQuery({
    queryKey: ['confluence', selectedTicker],
    queryFn: () => fetchConfluence(selectedTicker),
    enabled: !!selectedTicker,
    staleTime: 30_000,
  })

  const scanResults = scanData?.results ?? []
  const strongBuys = scanResults.filter((r) => r.confluence_level === 'STRONG_BUY').length
  const strongSells = scanResults.filter((r) => r.confluence_level === 'STRONG_SELL').length

  return (
    <div>
      <Header title="Confluence" subtitle="Multi-timeframe signal agreement (15m + 1h + 1d)" onRefresh={() => refetch()} isRefreshing={isFetching} />

      {/* Ticker lookup */}
      <div className="flex items-center gap-3 mb-6">
        <select
          value={selectedTicker}
          onChange={(e) => setSelectedTicker(e.target.value)}
          className="bg-bg-card border border-bg-border text-text-primary rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-accent/50"
        >
          <option value="">-- Select ticker --</option>
          {(tickerList ?? []).map((t) => <option key={t} value={t}>{t}</option>)}
        </select>
        {singleLoading && <span className="text-xs text-text-muted">Loading...</span>}
      </div>

      {/* Single ticker result */}
      {singleData && (
        <div className="mb-6 max-w-sm">
          <ConfluenceCard data={singleData} />
        </div>
      )}

      {/* Scan summary */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mb-6">
        <MetricCard title="Scanned" value={scanResults.length} icon={<Search size={18} />} />
        <MetricCard title="Strong BUY" value={strongBuys} accent="buy" icon={<TrendingUp size={18} />} />
        <MetricCard title="Strong SELL" value={strongSells} accent="sell" icon={<TrendingDown size={18} />} />
        <MetricCard title="With Signal" value={scanResults.filter((r) => r.confluence_level !== 'NEUTRAL').length} icon={<Layers size={18} />} />
      </div>

      {/* Scan results grid */}
      {scanLoading ? (
        <PageLoader />
      ) : scanResults.length === 0 ? (
        <div className="flex flex-col items-center justify-center h-48 text-center text-text-muted">
          <Layers size={36} className="mb-3 opacity-40" />
          <p>No confluence signals found. Market may be neutral across timeframes.</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {scanResults.map((r) => (
            <ConfluenceCard key={r.ticker} data={r} />
          ))}
        </div>
      )}
    </div>
  )
}
