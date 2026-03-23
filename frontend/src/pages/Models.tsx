import { useState } from 'react'
import { useQuery, useMutation } from '@tanstack/react-query'
import { motion } from 'framer-motion'
import { Brain, Trophy, Play, RefreshCw, CheckCircle } from 'lucide-react'
import { Header } from '../components/layout/Header'
import { PageLoader } from '../components/common/Loader'
import { fetchModels, triggerTrain } from '../api/endpoints'
import clsx from 'clsx'

const TICKERS = [
  'RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'HDFCBANK.NS', 'ICICIBANK.NS',
  'CRUDEOIL.MCX', 'GOLD.MCX', 'SILVER.MCX', 'NATURALGAS.MCX',
]

const MODEL_LABELS: Record<string, string> = {
  lstm: 'LSTM',
  rf: 'Random Forest',
  ppo: 'PPO RL Agent',
}

export function Models() {
  const [ticker, setTicker] = useState('RELIANCE.NS')
  const [trainMsg, setTrainMsg] = useState<string | null>(null)

  const { data, isLoading, refetch, isFetching } = useQuery({
    queryKey: ['models', ticker],
    queryFn: () => fetchModels(ticker),
  })

  const trainMutation = useMutation({
    mutationFn: ({ full }: { full: boolean }) => triggerTrain(ticker, full),
    onSuccess: (d) => {
      setTrainMsg(d.message)
      setTimeout(() => setTrainMsg(null), 5000)
    },
  })

  return (
    <div>
      <Header title="Models" subtitle="Champion model versions and training controls" onRefresh={() => refetch()} isRefreshing={isFetching} />

      <div className="flex flex-wrap items-center gap-3 mb-5">
        <select value={ticker} onChange={(e) => setTicker(e.target.value)}
          className="bg-bg-card border border-bg-border text-text-primary rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-accent/50">
          {TICKERS.map((t) => <option key={t} value={t}>{t}</option>)}
        </select>
        <button onClick={() => trainMutation.mutate({ full: false })}
          disabled={trainMutation.isPending}
          className="flex items-center gap-2 px-4 py-2 rounded-lg bg-accent/15 border border-accent/30 text-accent text-sm font-medium hover:bg-accent/25 disabled:opacity-50 transition-all">
          {trainMutation.isPending ? <RefreshCw size={14} className="animate-spin" /> : <Play size={14} />}
          Incremental Retrain
        </button>
        <button onClick={() => trainMutation.mutate({ full: true })}
          disabled={trainMutation.isPending}
          className="flex items-center gap-2 px-4 py-2 rounded-lg bg-bg-card border border-bg-border text-text-secondary text-sm font-medium hover:text-text-primary disabled:opacity-50 transition-all">
          <RefreshCw size={14} />
          Full Retrain
        </button>
      </div>

      {trainMsg && (
        <motion.div className="flex items-center gap-2 bg-buy/10 border border-buy/30 text-buy rounded-xl px-4 py-3 mb-5 text-sm"
          initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }}>
          <CheckCircle size={14} /> {trainMsg}
        </motion.div>
      )}

      {isLoading ? <PageLoader /> : (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {(data ?? []).map((model, i) => (
            <motion.div key={model.model_type}
              className={clsx('bg-bg-card border rounded-xl p-5 shadow-card', model.is_champion ? 'border-accent/30' : 'border-bg-border')}
              initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}
              transition={{ delay: i * 0.1 }}>
              <div className="flex items-start justify-between mb-4">
                <div className="flex items-center gap-2">
                  <div className="p-1.5 bg-accent/15 rounded-lg"><Brain size={14} className="text-accent" /></div>
                  <div>
                    <p className="font-semibold text-text-primary">{MODEL_LABELS[model.model_type] ?? model.model_type}</p>
                    <p className="text-xs text-text-muted">v{model.version}</p>
                  </div>
                </div>
                {model.is_champion && (
                  <div className="flex items-center gap-1 bg-hold/15 border border-hold/30 rounded-full px-2 py-0.5">
                    <Trophy size={10} className="text-hold" />
                    <span className="text-[10px] text-hold font-medium">Champion</span>
                  </div>
                )}
              </div>

              <div className="space-y-2.5">
                {[
                  { label: 'Sharpe Ratio', value: model.sharpe?.toFixed(2), good: model.sharpe > 1 },
                  { label: 'Win Rate', value: `${(model.win_rate * 100).toFixed(0)}%`, good: model.win_rate > 0.5 },
                  { label: 'Max Drawdown', value: `${(model.max_drawdown * 100).toFixed(1)}%`, good: model.max_drawdown < 0.2 },
                ].map(({ label, value, good }) => (
                  <div key={label} className="flex items-center justify-between">
                    <span className="text-xs text-text-muted">{label}</span>
                    <span className={clsx('text-sm font-mono font-medium', good ? 'text-buy' : 'text-sell')}>{value ?? '—'}</span>
                  </div>
                ))}
                <div className="flex items-center justify-between pt-1 border-t border-bg-border/50">
                  <span className="text-xs text-text-muted">Trained</span>
                  <span className="text-xs font-mono text-text-secondary">{model.trained_at ? new Date(model.trained_at).toLocaleDateString() : '—'}</span>
                </div>
              </div>
            </motion.div>
          ))}

          {(!data || data.length === 0) && (
            <div className="col-span-3 flex flex-col items-center justify-center h-48 text-center">
              <Brain size={36} className="text-text-muted mb-3 opacity-40" />
              <p className="text-text-secondary">No trained models yet.</p>
              <p className="text-text-muted text-sm mt-1">Use the train button or run the scheduler.</p>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
