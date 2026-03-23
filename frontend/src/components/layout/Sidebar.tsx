import { NavLink } from 'react-router-dom'
import { motion } from 'framer-motion'
import {
  LayoutDashboard,
  TrendingUp,
  Brain,
  Briefcase,
  ScanSearch,
  Activity,
  Zap,
  Radio,
  ClipboardList,
  Bell,
  Trophy,
  ShieldAlert,
  Layers,
} from 'lucide-react'
import clsx from 'clsx'
import { useAppStore } from '../../store'

const navItems = [
  { to: '/', icon: LayoutDashboard, label: 'Dashboard' },
  { to: '/analyze', icon: TrendingUp, label: 'Analyze' },
  { to: '/scanner', icon: ScanSearch, label: 'Scanner' },
  { to: '/confluence', icon: Layers, label: 'Confluence' },
  { to: '/experiments', icon: Brain, label: 'Experiment' },
  { to: '/portfolio', icon: Briefcase, label: 'Portfolio' },
  { to: '/hft', icon: Radio, label: 'HFT' },
  { to: '/paper', icon: ClipboardList, label: 'Paper Trade' },
  { to: '/leaderboard', icon: Trophy, label: 'Leaderboard' },
  { to: '/risk', icon: ShieldAlert, label: 'Risk' },
  { to: '/alerts', icon: Bell, label: 'Alerts' },
]

export function Sidebar() {
  const wsConnected = useAppStore((s) => s.wsConnected)

  return (
    <motion.aside
      className="fixed left-0 top-0 bottom-0 w-[220px] bg-bg-secondary border-r border-bg-border flex flex-col z-40"
      initial={{ x: -220, opacity: 0 }}
      animate={{ x: 0, opacity: 1 }}
      transition={{ duration: 0.4, ease: 'easeOut' }}
    >
      {/* Logo */}
      <div className="flex items-center gap-2.5 px-5 py-5 border-b border-bg-border">
        <div className="w-8 h-8 rounded-lg bg-accent/20 flex items-center justify-center">
          <Zap size={16} className="text-accent" />
        </div>
        <div>
          <p className="font-bold text-text-primary text-sm tracking-wide">StockAI</p>
          <p className="text-[10px] text-text-muted">Self-Learning System</p>
        </div>
      </div>

      {/* Nav */}
      <nav className="flex-1 px-3 py-4 space-y-0.5">
        {navItems.map(({ to, icon: Icon, label }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            className={({ isActive }) =>
              clsx(
                'flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all duration-150',
                isActive
                  ? 'bg-accent/15 text-accent border border-accent/20'
                  : 'text-text-secondary hover:text-text-primary hover:bg-bg-hover'
              )
            }
          >
            {({ isActive }) => (
              <>
                <Icon size={16} className={isActive ? 'text-accent' : ''} />
                {label}
              </>
            )}
          </NavLink>
        ))}
      </nav>

      {/* WS Status */}
      <div className="px-4 py-4 border-t border-bg-border">
        <div className="flex items-center gap-2">
          <div className="relative flex items-center justify-center w-3 h-3">
            <span
              className={clsx(
                'absolute inline-flex h-full w-full rounded-full opacity-75',
                wsConnected ? 'bg-buy animate-ping' : 'bg-text-muted'
              )}
            />
            <span className={clsx('relative inline-flex rounded-full h-2 w-2', wsConnected ? 'bg-buy' : 'bg-text-muted')} />
          </div>
          <Activity size={12} className="text-text-muted" />
          <span className="text-xs text-text-muted">{wsConnected ? 'Live feed' : 'Disconnected'}</span>
        </div>
      </div>
    </motion.aside>
  )
}
