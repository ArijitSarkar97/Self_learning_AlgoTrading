import { motion } from 'framer-motion'

interface Props {
  size?: number
  className?: string
}

export function Loader({ size = 32, className }: Props) {
  return (
    <div className={className}>
      <motion.div
        style={{ width: size, height: size, borderRadius: '50%', border: '2px solid transparent', borderTopColor: '#00d4aa' }}
        animate={{ rotate: 360 }}
        transition={{ duration: 0.8, repeat: Infinity, ease: 'linear' }}
      />
    </div>
  )
}

export function PageLoader() {
  return (
    <div className="flex h-full items-center justify-center">
      <div className="flex flex-col items-center gap-3">
        <Loader size={40} />
        <p className="text-text-secondary text-sm">Loading...</p>
      </div>
    </div>
  )
}
