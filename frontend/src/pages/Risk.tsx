import { useQuery } from '@tanstack/react-query'
import { motion } from 'framer-motion'
import { PieChart, AlertTriangle, BarChart3 } from 'lucide-react'
import { Header } from '../components/layout/Header'
import { MetricCard } from '../components/common/MetricCard'
import { PageLoader } from '../components/common/Loader'
import { fetchRiskOverview, fetchVaR } from '../api/endpoints'
import type { RiskOverview, VaRData } from '../api/endpoints'
import clsx from 'clsx'

function SectorBar({ sector, amount, maxAmount }: { sector: string; amount: number; maxAmount: number }) {
  const pct = maxAmount > 0 ? (amount / maxAmount) * 100 : 0
  return (
    <div className="flex items-center gap-3">
      <span className="text-xs text-text-secondary w-20 truncate">{sector}</span>
      <div className="flex-1 h-2 bg-bg-hover rounded-full overflow-hidden">
        <motion.div className="h-full bg-accent rounded-full" initial={{ width: 0 }} animate={{ width: `${pct}%` }} transition={{ duration: 0.5 }} />
      </div>
      <span className="text-xs font-mono text-text-primary w-20 text-right">{(amount / 100000).toFixed(1)}L</span>
    </div>
  )
}

export function Risk() {
  const { data: risk, isLoading: riskLoading, refetch, isFetching } = useQuery({
    queryKey: ['risk-overview'],
    queryFn: fetchRiskOverview,
    staleTime: 30_000,
  })

  const { data: varData, isLoading: varLoading } = useQuery({
    queryKey: ['risk-var'],
    queryFn: fetchVaR,
    staleTime: 60_000,
  })

  if (riskLoading) return <PageLoader />

  const r = risk as RiskOverview
  const v = varData as VaRData | undefined
  const sectorEntries = Object.entries(r.sector_exposure)
  const maxSector = Math.max(...sectorEntries.map(([, v]) => v), 1)

  return (
    <div>
      <Header title="Risk Dashboard" subtitle="Exposure, VaR, position sizing & sector analysis" onRefresh={() => refetch()} isRefreshing={isFetching} />

      {/* Metrics */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mb-6">
        <MetricCard title="Total Exposure" value={`${(r.total_exposure / 100000).toFixed(1)}L`} icon={<PieChart size={18} />} />
        <MetricCard title="Open Positions" value={r.open_positions} icon={<BarChart3 size={18} />} />
        <MetricCard
          title="Day P&L"
          value={<span className={r.daily_pnl >= 0 ? 'text-buy' : 'text-sell'}>{r.daily_pnl >= 0 ? '+' : ''}{r.daily_pnl.toFixed(0)}</span>}
          accent={r.daily_pnl >= 0 ? 'buy' : 'sell'}
        />
        <MetricCard
          title="Loss Limit Used"
          value={`${r.loss_limit_used_pct.toFixed(1)}%`}
          subtitle={`Limit: ${(r.daily_loss_limit / 1000).toFixed(0)}K`}
          icon={<AlertTriangle size={18} />}
          accent={r.loss_limit_used_pct > 80 ? 'sell' : r.loss_limit_used_pct > 50 ? 'hold' : 'default'}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 mb-6">
        {/* Sector Exposure */}
        <Section title="Sector Exposure">
          <div className="p-4 space-y-3">
            {sectorEntries.length === 0 ? (
              <p className="text-sm text-text-muted text-center py-4">No open positions</p>
            ) : (
              sectorEntries
                .sort((a, b) => b[1] - a[1])
                .map(([sector, amount]) => (
                  <SectorBar key={sector} sector={sector} amount={amount} maxAmount={maxSector} />
                ))
            )}
          </div>
        </Section>

        {/* Value at Risk */}
        <Section title="Value at Risk (VaR)">
          <div className="p-4">
            {varLoading ? (
              <PageLoader />
            ) : !v || v.positions.length === 0 ? (
              <p className="text-sm text-text-muted text-center py-4">No positions for VaR calculation</p>
            ) : (
              <>
                <div className="grid grid-cols-2 gap-4 mb-4">
                  <div className="bg-bg-hover rounded-lg p-3">
                    <p className="text-[11px] text-text-muted">VaR 95%</p>
                    <p className="text-lg font-mono font-bold text-sell">{v.var_95.toFixed(0)}</p>
                  </div>
                  <div className="bg-bg-hover rounded-lg p-3">
                    <p className="text-[11px] text-text-muted">VaR 99%</p>
                    <p className="text-lg font-mono font-bold text-sell">{v.var_99.toFixed(0)}</p>
                  </div>
                </div>
                <div className="space-y-2">
                  {v.positions.map((p) => (
                    <div key={p.ticker} className="flex items-center justify-between text-xs">
                      <span className="text-text-primary font-medium">{p.ticker}</span>
                      <span className="font-mono text-text-muted">Vol: {p.daily_vol}%</span>
                      <span className="font-mono text-sell">VaR: {p.var_95.toFixed(0)}</span>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        </Section>
      </div>

      {/* Position Risk Table */}
      {r.position_risks.length > 0 && (
        <Section title="Position Risk Breakdown">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-bg-border">
                {['Ticker', 'Qty', 'Risk/Share', 'Total Risk', 'Risk % of Capital'].map((h) => (
                  <th key={h} className="text-left px-4 py-3 text-xs text-text-secondary uppercase tracking-widest font-medium">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {r.position_risks.map((p) => (
                <tr key={p.ticker} className="border-b border-bg-border/50 hover:bg-bg-hover/50 transition-colors">
                  <td className="px-4 py-3 font-medium text-text-primary">{p.ticker}</td>
                  <td className="px-4 py-3 font-mono">{p.quantity}</td>
                  <td className="px-4 py-3 font-mono text-sell">{p.risk_per_share.toFixed(2)}</td>
                  <td className="px-4 py-3 font-mono text-sell">{p.total_risk.toFixed(0)}</td>
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-2">
                      <div className="w-16 h-1.5 bg-bg-hover rounded-full overflow-hidden">
                        <div className={clsx('h-full rounded-full', p.risk_pct > 3 ? 'bg-sell' : p.risk_pct > 1.5 ? 'bg-hold' : 'bg-buy')} style={{ width: `${Math.min(p.risk_pct * 10, 100)}%` }} />
                      </div>
                      <span className="font-mono text-xs">{p.risk_pct.toFixed(2)}%</span>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Section>
      )}
    </div>
  )
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <motion.div className="bg-bg-card border border-bg-border rounded-xl overflow-hidden shadow-card" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}>
      <div className="px-4 py-3 border-b border-bg-border">
        <p className="text-sm font-semibold text-text-primary">{title}</p>
      </div>
      {children}
    </motion.div>
  )
}
