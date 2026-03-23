import { useState } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { motion } from 'framer-motion'
import { Bell, Send, ToggleLeft, ToggleRight, CheckCircle, XCircle, Info } from 'lucide-react'
import { Header } from '../components/layout/Header'
import { MetricCard } from '../components/common/MetricCard'
import { PageLoader } from '../components/common/Loader'
import {
  fetchAlertsConfig,
  updateAlertsConfig,
  testTelegram,
  fetchAlertHistory,
  type AlertHistoryItem,
} from '../api/endpoints'
import clsx from 'clsx'

export function Alerts() {
  const qc = useQueryClient()

  // ---- State for form inputs ----
  const [botToken, setBotToken] = useState('')
  const [chatId, setChatId] = useState('')
  const [minConf, setMinConf] = useState(0.75)
  const [alertBuy, setAlertBuy] = useState(true)
  const [alertSell, setAlertSell] = useState(true)
  const [enabled, setEnabled] = useState(false)
  const [loaded, setLoaded] = useState(false)
  const [testResult, setTestResult] = useState<boolean | null>(null)

  // ---- Queries ----
  const { data: config, isPending: configLoading } = useQuery({
    queryKey: ['alerts-config'],
    queryFn: fetchAlertsConfig,
    staleTime: 10_000,
  })

  // Sync config into local state once loaded
  if (config && !loaded) {
    setBotToken(config.telegram_bot_token || '')
    setChatId(config.telegram_chat_id || '')
    setMinConf(config.min_confidence ?? 0.75)
    setAlertBuy(config.alert_on_buy ?? true)
    setAlertSell(config.alert_on_sell ?? true)
    setEnabled(config.enabled ?? false)
    setLoaded(true)
  }

  const { data: historyData, isPending: histLoading, refetch: refetchHistory } = useQuery({
    queryKey: ['alerts-history'],
    queryFn: () => fetchAlertHistory(100),
    staleTime: 15_000,
  })

  // ---- Mutations ----
  const saveMut = useMutation({
    mutationFn: () =>
      updateAlertsConfig({
        telegram_bot_token: botToken,
        telegram_chat_id: chatId,
        enabled,
        min_confidence: minConf,
        alert_on_buy: alertBuy,
        alert_on_sell: alertSell,
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['alerts-config'] })
    },
  })

  const testMut = useMutation({
    mutationFn: testTelegram,
    onSuccess: (data) => {
      setTestResult(data.success)
      setTimeout(() => setTestResult(null), 5000)
    },
    onError: () => {
      setTestResult(false)
      setTimeout(() => setTestResult(null), 5000)
    },
  })

  const alerts: AlertHistoryItem[] = historyData?.alerts ?? []
  const totalSent = alerts.filter((a) => a.sent).length
  const totalFailed = alerts.filter((a) => !a.sent).length

  if (configLoading) return <PageLoader />

  return (
    <div>
      <Header
        title="Alerts"
        subtitle="Telegram notifications for trading signals"
        onRefresh={() => {
          qc.invalidateQueries({ queryKey: ['alerts-config'] })
          refetchHistory()
        }}
      />

      {/* Metrics row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 mb-6">
        <MetricCard
          title="Status"
          value={enabled ? 'Active' : 'Disabled'}
          icon={<Bell size={18} />}
          accent={enabled ? 'buy' : 'hold'}
        />
        <MetricCard
          title="Min Confidence"
          value={`${(minConf * 100).toFixed(0)}%`}
          icon={<Info size={18} />}
        />
        <MetricCard
          title="Alerts Sent"
          value={totalSent}
          accent="buy"
          subtitle={`${totalFailed} failed`}
        />
        <MetricCard
          title="Total Alerts"
          value={alerts.length}
          subtitle="Last 200 stored"
        />
      </div>

      {/* Config panel */}
      <motion.div
        className="bg-bg-card border border-bg-border rounded-xl p-6 shadow-card mb-6"
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.35 }}
      >
        <h2 className="text-sm font-bold text-text-primary uppercase tracking-widest mb-5">
          Telegram Configuration
        </h2>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {/* Bot Token */}
          <div>
            <label className="block text-xs text-text-secondary mb-1.5 font-medium">
              Bot Token
            </label>
            <input
              type="password"
              value={botToken}
              onChange={(e) => setBotToken(e.target.value)}
              placeholder="123456:ABC-DEF..."
              className="w-full bg-bg-primary border border-bg-border rounded-lg px-3 py-2 text-sm text-text-primary placeholder:text-text-muted focus:outline-none focus:border-accent/50 transition-colors"
            />
          </div>

          {/* Chat ID */}
          <div>
            <label className="block text-xs text-text-secondary mb-1.5 font-medium">
              Chat ID
            </label>
            <input
              type="text"
              value={chatId}
              onChange={(e) => setChatId(e.target.value)}
              placeholder="-1001234567890"
              className="w-full bg-bg-primary border border-bg-border rounded-lg px-3 py-2 text-sm text-text-primary placeholder:text-text-muted focus:outline-none focus:border-accent/50 transition-colors"
            />
          </div>

          {/* Min Confidence Slider */}
          <div className="md:col-span-2">
            <label className="block text-xs text-text-secondary mb-1.5 font-medium">
              Minimum Confidence: <span className="text-accent font-mono">{(minConf * 100).toFixed(0)}%</span>
            </label>
            <input
              type="range"
              min={0.5}
              max={0.99}
              step={0.01}
              value={minConf}
              onChange={(e) => setMinConf(parseFloat(e.target.value))}
              className="w-full accent-accent"
            />
            <div className="flex justify-between text-[10px] text-text-muted mt-1">
              <span>50%</span>
              <span>75%</span>
              <span>99%</span>
            </div>
          </div>
        </div>

        {/* Toggle switches */}
        <div className="flex flex-wrap gap-6 mt-5">
          <ToggleSwitch label="Alert on BUY" value={alertBuy} onChange={setAlertBuy} />
          <ToggleSwitch label="Alert on SELL" value={alertSell} onChange={setAlertSell} />
          <ToggleSwitch label="Alerts Enabled" value={enabled} onChange={setEnabled} accent />
        </div>

        {/* Action buttons */}
        <div className="flex flex-wrap items-center gap-3 mt-6 pt-5 border-t border-bg-border">
          <button
            onClick={() => saveMut.mutate()}
            disabled={saveMut.isPending}
            className="flex items-center gap-1.5 px-4 py-2 rounded-lg bg-accent text-bg-primary text-xs font-semibold hover:bg-accent/90 transition-colors disabled:opacity-50"
          >
            {saveMut.isPending ? 'Saving...' : 'Save Config'}
          </button>

          <button
            onClick={() => testMut.mutate()}
            disabled={testMut.isPending}
            className="flex items-center gap-1.5 px-4 py-2 rounded-lg border border-accent/40 text-accent text-xs font-semibold hover:bg-accent/10 transition-colors disabled:opacity-50"
          >
            <Send size={12} />
            {testMut.isPending ? 'Sending...' : 'Send Test Message'}
          </button>

          {testResult !== null && (
            <motion.span
              initial={{ opacity: 0, x: -10 }}
              animate={{ opacity: 1, x: 0 }}
              className={clsx('flex items-center gap-1 text-xs font-medium', testResult ? 'text-buy' : 'text-sell')}
            >
              {testResult ? <CheckCircle size={14} /> : <XCircle size={14} />}
              {testResult ? 'Sent successfully!' : 'Failed to send'}
            </motion.span>
          )}

          {saveMut.isSuccess && (
            <motion.span
              initial={{ opacity: 0, x: -10 }}
              animate={{ opacity: 1, x: 0 }}
              className="flex items-center gap-1 text-xs font-medium text-buy"
            >
              <CheckCircle size={14} /> Saved
            </motion.span>
          )}
        </div>
      </motion.div>

      {/* Alert History */}
      <motion.div
        className="bg-bg-card border border-bg-border rounded-xl overflow-hidden shadow-card"
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.35, delay: 0.1 }}
      >
        <div className="px-5 py-4 border-b border-bg-border">
          <h2 className="text-sm font-bold text-text-primary uppercase tracking-widest">
            Alert History
          </h2>
        </div>

        {histLoading ? (
          <div className="p-8 flex justify-center">
            <PageLoader />
          </div>
        ) : alerts.length === 0 ? (
          <div className="p-8 text-center text-text-muted text-sm">
            No alerts sent yet. Configure Telegram and enable alerts above.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-bg-border">
                  {['Time', 'Ticker', 'Signal', 'Confidence', 'Entry', 'Status'].map((h) => (
                    <th
                      key={h}
                      className="text-left px-4 py-3 text-xs text-text-secondary uppercase tracking-widest font-medium"
                    >
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[...alerts].reverse().map((a, i) => (
                  <tr
                    key={i}
                    className="border-b border-bg-border/50 hover:bg-bg-hover/50 transition-colors"
                  >
                    <td className="px-4 py-2.5 text-text-muted font-mono text-xs">
                      {new Date(a.time).toLocaleString('en-IN', {
                        day: '2-digit',
                        month: 'short',
                        hour: '2-digit',
                        minute: '2-digit',
                      })}
                    </td>
                    <td className="px-4 py-2.5 text-text-primary font-semibold">{a.ticker}</td>
                    <td className="px-4 py-2.5">
                      <span
                        className={clsx(
                          'px-2 py-0.5 rounded text-xs font-bold',
                          a.signal === 'BUY'
                            ? 'bg-buy/15 text-buy'
                            : 'bg-sell/15 text-sell'
                        )}
                      >
                        {a.signal}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 font-mono text-text-primary">
                      {(a.confidence * 100).toFixed(0)}%
                    </td>
                    <td className="px-4 py-2.5 font-mono text-text-primary">
                      {a.entry?.toFixed(2) ?? '-'}
                    </td>
                    <td className="px-4 py-2.5">
                      {a.sent ? (
                        <span className="flex items-center gap-1 text-buy text-xs">
                          <CheckCircle size={12} /> Sent
                        </span>
                      ) : (
                        <span className="flex items-center gap-1 text-sell text-xs">
                          <XCircle size={12} /> Failed
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </motion.div>
    </div>
  )
}

// ---- Helper: Toggle Switch ----
function ToggleSwitch({
  label,
  value,
  onChange,
  accent,
}: {
  label: string
  value: boolean
  onChange: (v: boolean) => void
  accent?: boolean
}) {
  return (
    <button
      onClick={() => onChange(!value)}
      className="flex items-center gap-2 text-sm text-text-secondary hover:text-text-primary transition-colors"
    >
      {value ? (
        <ToggleRight
          size={22}
          className={accent ? 'text-accent' : 'text-buy'}
        />
      ) : (
        <ToggleLeft size={22} className="text-text-muted" />
      )}
      <span className="text-xs font-medium">{label}</span>
    </button>
  )
}
