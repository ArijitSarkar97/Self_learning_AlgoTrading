import { motion } from 'framer-motion'
import { RefreshCw, Clock } from 'lucide-react'
import { format } from 'date-fns'
import { useState, useEffect } from 'react'

interface Props {
  title: string
  subtitle?: string
  onRefresh?: () => void
  isRefreshing?: boolean
}

export function Header({ title, subtitle, onRefresh, isRefreshing }: Props) {
  const [now, setNow] = useState(new Date())

  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), 1000)
    return () => clearInterval(id)
  }, [])

  return (
    <motion.div
      className="flex items-center justify-between mb-6"
      initial={{ opacity: 0, y: -10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
    >
      <div>
        <h1 className="text-xl font-bold text-text-primary">{title}</h1>
        {subtitle && <p className="text-sm text-text-secondary mt-0.5">{subtitle}</p>}
      </div>
      <div className="flex items-center gap-4">
        <div className="flex items-center gap-1.5 text-text-muted text-xs font-mono">
          <Clock size={12} />
          <span>IST {format(now, 'HH:mm:ss')}</span>
        </div>
        {onRefresh && (
          <button
            onClick={onRefresh}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-bg-border text-text-secondary hover:text-accent hover:border-accent/40 text-xs font-medium transition-all"
          >
            <motion.div animate={isRefreshing ? { rotate: 360 } : { rotate: 0 }} transition={{ duration: 0.6, repeat: isRefreshing ? Infinity : 0, ease: 'linear' }}>
              <RefreshCw size={12} />
            </motion.div>
            Refresh
          </button>
        )}
      </div>
    </motion.div>
  )
}
