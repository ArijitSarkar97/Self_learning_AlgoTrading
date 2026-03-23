import { BrowserRouter, Routes, Route } from 'react-router-dom'
import { QueryClientProvider } from '@tanstack/react-query'
import { AnimatePresence } from 'framer-motion'
import { queryClient } from './api/client'
import { AppShell } from './components/layout/AppShell'
import { Dashboard } from './pages/Dashboard'
import { Analyze } from './pages/Analyze'
import { Scanner } from './pages/Scanner'
import { Experiments } from './pages/Experiments'
import { Portfolio } from './pages/Portfolio'
import { HFT } from './pages/HFT'
import { PaperTrading } from './pages/PaperTrading'
import { Alerts } from './pages/Alerts'
import { StrategyLeaderboard } from './pages/StrategyLeaderboard'
import { Risk } from './pages/Risk'
import { Confluence } from './pages/Confluence'

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <AnimatePresence mode="wait">
          <Routes>
            <Route element={<AppShell />}>
              <Route index element={<Dashboard />} />
              <Route path="analyze" element={<Analyze />} />
              <Route path="scanner" element={<Scanner />} />
              <Route path="experiments" element={<Experiments />} />
              <Route path="portfolio" element={<Portfolio />} />
              <Route path="hft" element={<HFT />} />
              <Route path="paper" element={<PaperTrading />} />
              <Route path="alerts" element={<Alerts />} />
              <Route path="leaderboard" element={<StrategyLeaderboard />} />
              <Route path="risk" element={<Risk />} />
              <Route path="confluence" element={<Confluence />} />
            </Route>
          </Routes>
        </AnimatePresence>
      </BrowserRouter>
    </QueryClientProvider>
  )
}
