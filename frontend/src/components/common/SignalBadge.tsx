import { motion } from 'framer-motion'
import clsx from 'clsx'
import type { SignalType } from '../../types'

interface Props {
  signal: SignalType
  size?: 'sm' | 'md' | 'lg'
  animate?: boolean
}

const colorMap: Record<SignalType, string> = {
  BUY: 'bg-buy/20 text-buy border border-buy/30',
  SELL: 'bg-sell/20 text-sell border border-sell/30',
  HOLD: 'bg-hold/20 text-hold border border-hold/30',
}

const sizeMap = {
  sm: 'text-xs px-2 py-0.5 font-medium',
  md: 'text-sm px-3 py-1 font-semibold',
  lg: 'text-base px-4 py-1.5 font-bold',
}

export function SignalBadge({ signal, size = 'md', animate = false }: Props) {
  return (
    <motion.span
      className={clsx('inline-flex items-center rounded-full font-mono tracking-wider', colorMap[signal], sizeMap[size])}
      initial={animate ? { scale: 0.8, opacity: 0 } : false}
      animate={animate ? { scale: 1, opacity: 1 } : false}
      transition={{ type: 'spring', stiffness: 300, damping: 20 }}
    >
      {signal}
    </motion.span>
  )
}
