import { motion } from 'framer-motion'
import { TrendingUp, TrendingDown, Minus, ChevronRight } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import clsx from 'clsx'
import { SignalBadge } from '../common/SignalBadge'
import { AnimatedNumber } from '../common/AnimatedNumber'
import { useAppStore } from '../../store'
import type { WatchlistItem } from '../../types'

interface Props {
  item: WatchlistItem
  index: number
}

const signalIcons = {
  BUY: TrendingUp,
  SELL: TrendingDown,
  HOLD: Minus,
}

const signalBg = {
  BUY: 'hover:border-buy/40',
  SELL: 'hover:border-sell/40',
  HOLD: 'hover:border-hold/40',
}

export function SignalCard({ item, index }: Props) {
  const navigate = useNavigate()
  const { setSelectedTicker } = useAppStore()
  const livePrice = useAppStore((s) => s.prices[item.ticker])
  const signal = item.signal ?? 'HOLD'
  const Icon = signalIcons[signal] ?? Minus

  const price = livePrice?.ltp ?? item.live_price ?? item.entry_price ?? 0
  const changePct = livePrice?.change_pct ?? item.change_pct ?? 0
  const hasSignal = !!item.latest_signal

  const handleClick = () => {
    setSelectedTicker(item.ticker)
    navigate('/analyze')
  }

  return (
    <motion.div
      className={clsx(
        'bg-bg-card border border-bg-border rounded-xl p-4 cursor-pointer transition-colors shadow-card',
        hasSignal ? signalBg[signal] : 'hover:border-text-muted/40'
      )}
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, delay: index * 0.07 }}
      whileHover={{ y: -3, transition: { duration: 0.15 } }}
      onClick={handleClick}
    >
      {/* Top row */}
      <div className="flex items-start justify-between mb-3">
        <div>
          <p className="font-semibold text-text-primary text-sm">{item.display_name ?? item.ticker.replace(/\.(NS|BO|MCX)$/, '')}</p>
          <p className="text-[11px] text-text-muted">{item.exchange ?? (item.ticker.includes('.MCX') ? 'MCX' : item.ticker.includes('.BO') ? 'BSE' : 'NSE')}</p>
        </div>
        <div className="flex items-center gap-1.5">
          {hasSignal ? (
            <>
              <div className={clsx('p-1 rounded-md', {
                'bg-buy/15': signal === 'BUY',
                'bg-sell/15': signal === 'SELL',
                'bg-hold/15': signal === 'HOLD',
              })}>
                <Icon size={14} className={clsx({
                  'text-buy': signal === 'BUY',
                  'text-sell': signal === 'SELL',
                  'text-hold': signal === 'HOLD',
                })} />
              </div>
              <SignalBadge signal={signal} size="sm" />
            </>
          ) : (
            <span className="text-[11px] text-text-muted bg-bg-hover px-2 py-0.5 rounded-md">No signal</span>
          )}
        </div>
      </div>

      {/* Price */}
      <div className="flex items-end justify-between mb-3">
        <div>
          <p className="text-xs text-text-muted mb-0.5">LTP</p>
          <AnimatedNumber value={price} prefix="₹" className="text-lg font-bold font-mono text-text-primary" />
        </div>
        <div className={clsx('text-sm font-mono font-semibold', changePct >= 0 ? 'text-buy' : 'text-sell')}>
          {changePct >= 0 ? '+' : ''}{changePct.toFixed(2)}%
        </div>
      </div>

      {/* Confidence bar */}
      <div className="mb-3">
        <div className="flex justify-between text-[11px] text-text-muted mb-1">
          <span>Confidence</span>
          <span className="font-mono">{hasSignal ? `${((item.confidence ?? 0) * 100).toFixed(0)}%` : '—'}</span>
        </div>
        <div className="h-1.5 bg-bg-hover rounded-full overflow-hidden">
          <motion.div
            className={clsx('h-full rounded-full', {
              'bg-buy': signal === 'BUY',
              'bg-sell': signal === 'SELL',
              'bg-hold': signal === 'HOLD',
              'bg-text-muted': !hasSignal,
            })}
            initial={{ width: 0 }}
            animate={{ width: hasSignal ? `${(item.confidence ?? 0) * 100}%` : '0%' }}
            transition={{ duration: 0.6, delay: index * 0.07 + 0.2, ease: 'easeOut' }}
          />
        </div>
      </div>

      {/* SL / TP */}
      <div className="grid grid-cols-2 gap-2 text-[11px]">
        <div className="bg-sell/10 rounded-lg px-2 py-1.5">
          <p className="text-text-muted">Stop Loss</p>
          <p className="font-mono text-sell font-medium">{item.stop_loss ? `₹${item.stop_loss.toFixed(2)}` : '—'}</p>
        </div>
        <div className="bg-buy/10 rounded-lg px-2 py-1.5">
          <p className="text-text-muted">Target</p>
          <p className="font-mono text-buy font-medium">{item.take_profit ? `₹${item.take_profit.toFixed(2)}` : '—'}</p>
        </div>
      </div>

      <div className="flex items-center justify-end mt-2 text-text-muted">
        <ChevronRight size={14} />
      </div>
    </motion.div>
  )
}
