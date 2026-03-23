import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { motion } from 'framer-motion'
import { Trophy, RefreshCw } from 'lucide-react'
import { Header } from '../components/layout/Header'
import { MetricCard } from '../components/common/MetricCard'
import { PageLoader } from '../components/common/Loader'
import { fetchLeaderboard, resolveStrategies } from '../api/endpoints'
import type { LeaderboardEntry } from '../api/endpoints'
import clsx from 'clsx'

export function StrategyLeaderboard() {
  const qc = useQueryClient()
  const { data, isLoading, refetch, isFetching } = useQuery({
    queryKey: ['leaderboard'],
    queryFn: fetchLeaderboard,
    staleTime: 30_000,
  })

  const resolveMut = useMutation({
    mutationFn: resolveStrategies,
    onSuccess: () => qc.invalidateQueries({ queryKey: ['leaderboard'] }),
  })

  if (isLoading) return <PageLoader />

  const entries: LeaderboardEntry[] = data?.leaderboard ?? []
  const totalSignals = entries.reduce((s, e) => s + e.total_signals, 0)
  const totalPnl = entries.reduce((s, e) => s + e.total_pnl, 0)
  const avgWinRate = entries.length ? entries.reduce((s, e) => s + e.win_rate, 0) / entries.length : 0

  return (
    <div>
      <Header title="Strategy Leaderboard" subtitle="Performance attribution across all strategies" onRefresh={() => refetch()} isRefreshing={isFetching} />

      <div className="flex items-center gap-3 mb-6">
        <button
          onClick={() => resolveMut.mutate()}
          disabled={resolveMut.isPending}
          className="flex items-center gap-1.5 px-4 py-2 rounded-lg bg-accent/15 border border-accent/30 text-accent text-xs font-medium hover:bg-accent/25 transition-all disabled:opacity-50"
        >
          <RefreshCw size={12} className={resolveMut.isPending ? 'animate-spin' : ''} />
          Resolve Pending Signals
        </button>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mb-6">
        <MetricCard title="Strategies" value={entries.length} icon={<Trophy size={18} />} />
        <MetricCard title="Total Signals" value={totalSignals} />
        <MetricCard title="Total P&L" value={<span className={totalPnl >= 0 ? 'text-buy' : 'text-sell'}>{totalPnl >= 0 ? '+' : ''}{totalPnl.toFixed(0)}</span>} accent={totalPnl >= 0 ? 'buy' : 'sell'} />
        <MetricCard title="Avg Win Rate" value={`${avgWinRate.toFixed(1)}%`} accent={avgWinRate >= 50 ? 'buy' : 'sell'} />
      </div>

      {entries.length === 0 ? (
        <div className="flex flex-col items-center justify-center h-48 text-center text-text-muted">
          <Trophy size={36} className="mb-3 opacity-40" />
          <p>No strategy data yet. Generate signals to start tracking.</p>
        </div>
      ) : (
        <motion.div className="bg-bg-card border border-bg-border rounded-xl overflow-hidden shadow-card" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}>
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-bg-border">
                {['#', 'Strategy', 'Score', 'Win Rate', 'W/L', 'Signals', 'Pending', 'P&L', 'Avg Conf'].map((h) => (
                  <th key={h} className="text-left px-4 py-3 text-xs text-text-secondary uppercase tracking-widest font-medium">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {entries.map((e, i) => (
                <motion.tr key={e.strategy} className="border-b border-bg-border/50 hover:bg-bg-hover/50 transition-colors" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: i * 0.03 }}>
                  <td className="px-4 py-3 text-text-muted font-mono">{i + 1}</td>
                  <td className="px-4 py-3 font-medium text-text-primary">{e.strategy}</td>
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-2">
                      <div className="w-16 h-1.5 bg-bg-hover rounded-full overflow-hidden">
                        <div className="h-full bg-accent rounded-full" style={{ width: `${Math.min(e.score * 100, 100)}%` }} />
                      </div>
                      <span className="font-mono text-xs text-accent">{e.score.toFixed(3)}</span>
                    </div>
                  </td>
                  <td className={clsx('px-4 py-3 font-mono', e.win_rate >= 50 ? 'text-buy' : 'text-sell')}>{e.win_rate.toFixed(1)}%</td>
                  <td className="px-4 py-3 font-mono text-text-secondary">{e.wins}/{e.losses}</td>
                  <td className="px-4 py-3 font-mono text-text-secondary">{e.total_signals}</td>
                  <td className="px-4 py-3 font-mono text-text-muted">{e.pending}</td>
                  <td className={clsx('px-4 py-3 font-mono font-medium', e.total_pnl >= 0 ? 'text-buy' : 'text-sell')}>
                    {e.total_pnl >= 0 ? '+' : ''}{e.total_pnl.toFixed(0)}
                  </td>
                  <td className="px-4 py-3 font-mono text-text-secondary">{e.avg_confidence.toFixed(1)}%</td>
                </motion.tr>
              ))}
            </tbody>
          </table>
        </motion.div>
      )}
    </div>
  )
}
