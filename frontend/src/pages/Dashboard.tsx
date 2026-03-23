import { useQuery } from '@tanstack/react-query'
import { motion } from 'framer-motion'
import { TrendingUp, TrendingDown, Minus, Activity, Zap } from 'lucide-react'
import { Header } from '../components/layout/Header'
import { SignalCard } from '../components/signal/SignalCard'
import { MetricCard } from '../components/common/MetricCard'
import { PageLoader } from '../components/common/Loader'
import { fetchWatchlist } from '../api/endpoints'
import type { WatchlistItem } from '../types'

function SummaryStats({ items }: { items: WatchlistItem[] }) {
  const withSignal = items.filter((i) => i.latest_signal)
  const buys = withSignal.filter((i) => i.signal === 'BUY').length
  const sells = withSignal.filter((i) => i.signal === 'SELL').length
  const holds = withSignal.filter((i) => i.signal === 'HOLD').length
  const avgConf = withSignal.length ? withSignal.reduce((s, i) => s + (i.confidence ?? 0), 0) / withSignal.length : 0

  return (
    <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mb-6">
      <MetricCard title="BUY Signals" value={<span className="text-buy">{buys}</span>} icon={<TrendingUp size={18} />} accent="buy" />
      <MetricCard title="SELL Signals" value={<span className="text-sell">{sells}</span>} icon={<TrendingDown size={18} />} accent="sell" />
      <MetricCard title="HOLD Signals" value={<span className="text-hold">{holds}</span>} icon={<Minus size={18} />} accent="hold" />
      <MetricCard
        title="Avg Confidence"
        value={<span className="text-accent">{(avgConf * 100).toFixed(0)}%</span>}
        icon={<Activity size={18} />}
      />
    </div>
  )
}

export function Dashboard() {
  const { data, isLoading, refetch, isFetching } = useQuery({
    queryKey: ['watchlist'],
    queryFn: fetchWatchlist,
    refetchInterval: 60_000,
  })

  if (isLoading) return <PageLoader />

  const items = data ?? []

  return (
    <div>
      <Header
        title="Dashboard"
        subtitle="Live signal overview for all watchlist tickers"
        onRefresh={() => refetch()}
        isRefreshing={isFetching}
      />

      {items.length > 0 && <SummaryStats items={items} />}

      {items.length === 0 ? (
        <motion.div
          className="flex flex-col items-center justify-center h-64 text-center"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
        >
          <Zap size={40} className="text-text-muted mb-3" />
          <p className="text-text-secondary font-medium">No signals yet</p>
          <p className="text-text-muted text-sm mt-1">Run the scheduler or use the CLI to generate signals.</p>
        </motion.div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {items.map((item, idx) => (
            <SignalCard key={item.ticker} item={item} index={idx} />
          ))}
        </div>
      )}
    </div>
  )
}
