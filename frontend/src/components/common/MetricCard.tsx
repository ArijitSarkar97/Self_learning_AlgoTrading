import { motion } from 'framer-motion'
import clsx from 'clsx'
import type { ReactNode } from 'react'

interface Props {
  title: string
  value: ReactNode
  subtitle?: string
  icon?: ReactNode
  accent?: 'default' | 'buy' | 'sell' | 'hold'
  className?: string
}

const accentMap = {
  default: 'border-bg-border hover:border-accent/40',
  buy: 'border-buy/20 hover:border-buy/50',
  sell: 'border-sell/20 hover:border-sell/50',
  hold: 'border-hold/20 hover:border-hold/50',
}

export function MetricCard({ title, value, subtitle, icon, accent = 'default', className }: Props) {
  return (
    <motion.div
      className={clsx(
        'bg-bg-card border rounded-xl p-5 shadow-card transition-colors duration-200',
        accentMap[accent],
        className
      )}
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35 }}
      whileHover={{ y: -2 }}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <p className="text-xs text-text-secondary uppercase tracking-widest font-medium mb-2">{title}</p>
          <div className="text-xl font-bold text-text-primary font-mono">{value}</div>
          {subtitle && <p className="text-xs text-text-muted mt-1">{subtitle}</p>}
        </div>
        {icon && (
          <div className="text-accent opacity-60 shrink-0 mt-0.5">{icon}</div>
        )}
      </div>
    </motion.div>
  )
}
