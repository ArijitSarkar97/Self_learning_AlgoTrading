import { useQuery } from '@tanstack/react-query'
import { motion } from 'framer-motion'
import { Briefcase, TrendingUp, TrendingDown, Wallet } from 'lucide-react'
import { Header } from '../components/layout/Header'
import { MetricCard } from '../components/common/MetricCard'
import { PageLoader } from '../components/common/Loader'
import { fetchPortfolio } from '../api/endpoints'
import clsx from 'clsx'

export function Portfolio() {
  const { data, isLoading, refetch, isFetching } = useQuery({
    queryKey: ['portfolio'],
    queryFn: fetchPortfolio,
    staleTime: 30_000,
  })

  if (isLoading) return <PageLoader />

  const portfolio = data
  const totalPnl = (portfolio?.positions ?? []).reduce((s, p) => s + p.pnl, 0)
  const equity = portfolio?.funds?.[0]?.equityAmount ?? 0
  const commodity = portfolio?.funds?.[0]?.commodityAmount ?? 0

  return (
    <div>
      <Header title="Portfolio" subtitle="Fyers positions, holdings and funds" onRefresh={() => refetch()} isRefreshing={isFetching} />

      {portfolio?.error ? (
        <div className="bg-sell/10 border border-sell/30 rounded-xl p-4 text-sell text-sm">
          {portfolio.error} — Run: <code className="font-mono bg-bg-card px-1.5 py-0.5 rounded">python -m cli.main fyers login</code>
        </div>
      ) : (
        <>
          {/* Summary */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mb-6">
            <MetricCard title="Day P&L" value={<span className={totalPnl >= 0 ? 'text-buy' : 'text-sell'}>₹{totalPnl.toFixed(0)}</span>} icon={totalPnl >= 0 ? <TrendingUp size={18} /> : <TrendingDown size={18} />} accent={totalPnl >= 0 ? 'buy' : 'sell'} />
            <MetricCard title="Positions" value={portfolio?.positions?.length ?? 0} icon={<Briefcase size={18} />} />
            <MetricCard title="Equity Funds" value={`₹${equity.toFixed(0)}`} icon={<Wallet size={18} />} />
            <MetricCard title="Commodity Funds" value={`₹${commodity.toFixed(0)}`} icon={<Wallet size={18} />} />
          </div>

          {/* Positions */}
          {(portfolio?.positions?.length ?? 0) > 0 && (
            <Section title="Open Positions">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-bg-border text-xs text-text-muted uppercase">
                    {['Symbol', 'Side', 'Qty', 'Avg', 'LTP', 'P&L', 'P&L%'].map((h) => (
                      <th key={h} className="px-4 py-3 text-left font-medium tracking-wider">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {portfolio!.positions.map((p, i) => (
                    <motion.tr key={p.symbol} className="border-b border-bg-border/50 hover:bg-bg-hover transition-colors"
                      initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: i * 0.05 }}>
                      <td className="px-4 py-3 font-medium text-text-primary">{p.symbol}</td>
                      <td className="px-4 py-3"><span className={clsx('text-xs font-medium', p.side === 'BUY' ? 'text-buy' : 'text-sell')}>{p.side}</span></td>
                      <td className="px-4 py-3 font-mono">{p.qty}</td>
                      <td className="px-4 py-3 font-mono">₹{p.avg_price?.toFixed(2)}</td>
                      <td className="px-4 py-3 font-mono">₹{p.ltp?.toFixed(2)}</td>
                      <td className={clsx('px-4 py-3 font-mono font-medium', p.pnl >= 0 ? 'text-buy' : 'text-sell')}>₹{p.pnl?.toFixed(0)}</td>
                      <td className={clsx('px-4 py-3 font-mono', p.pnl_pct >= 0 ? 'text-buy' : 'text-sell')}>{p.pnl_pct >= 0 ? '+' : ''}{p.pnl_pct?.toFixed(2)}%</td>
                    </motion.tr>
                  ))}
                </tbody>
              </table>
            </Section>
          )}

          {/* Holdings */}
          {(portfolio?.holdings?.length ?? 0) > 0 && (
            <Section title="Holdings" className="mt-5">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-bg-border text-xs text-text-muted uppercase">
                    {['Symbol', 'Qty', 'Avg', 'LTP', 'Market Value', 'P&L', 'P&L%'].map((h) => (
                      <th key={h} className="px-4 py-3 text-left font-medium tracking-wider">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {portfolio!.holdings.map((h, i) => (
                    <motion.tr key={h.symbol} className="border-b border-bg-border/50 hover:bg-bg-hover transition-colors"
                      initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: i * 0.05 }}>
                      <td className="px-4 py-3 font-medium text-text-primary">{h.symbol}</td>
                      <td className="px-4 py-3 font-mono">{h.qty}</td>
                      <td className="px-4 py-3 font-mono">₹{h.avg_price?.toFixed(2)}</td>
                      <td className="px-4 py-3 font-mono">₹{h.ltp?.toFixed(2)}</td>
                      <td className="px-4 py-3 font-mono">₹{h.market_val?.toFixed(0)}</td>
                      <td className={clsx('px-4 py-3 font-mono font-medium', h.pnl >= 0 ? 'text-buy' : 'text-sell')}>₹{h.pnl?.toFixed(0)}</td>
                      <td className={clsx('px-4 py-3 font-mono', h.pnl_pct >= 0 ? 'text-buy' : 'text-sell')}>{h.pnl_pct >= 0 ? '+' : ''}{h.pnl_pct?.toFixed(2)}%</td>
                    </motion.tr>
                  ))}
                </tbody>
              </table>
            </Section>
          )}

          {(!portfolio?.positions?.length && !portfolio?.holdings?.length) && (
            <div className="flex flex-col items-center justify-center h-48 text-center">
              <Briefcase size={36} className="text-text-muted mb-3 opacity-40" />
              <p className="text-text-secondary">No open positions or holdings.</p>
            </div>
          )}
        </>
      )}
    </div>
  )
}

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
