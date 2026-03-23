import { create } from 'zustand'
import type { PriceUpdate } from '../types'

interface PriceData {
  ltp: number
  change_pct: number
  high: number
  low: number
}

interface AppStore {
  prices: Record<string, PriceData>
  wsConnected: boolean
  selectedTicker: string
  selectedInterval: string
  setPrice: (ticker: string, data: PriceData) => void
  setPrices: (prices: Record<string, PriceData>) => void
  setWsConnected: (connected: boolean) => void
  setSelectedTicker: (ticker: string) => void
  setSelectedInterval: (interval: string) => void
  handlePriceUpdate: (msg: PriceUpdate) => void
}

export const useAppStore = create<AppStore>((set) => ({
  prices: {},
  wsConnected: false,
  selectedTicker: 'RELIANCE.NS',
  selectedInterval: '15m',

  setPrice: (ticker, data) =>
    set((s) => ({ prices: { ...s.prices, [ticker]: data } })),

  setPrices: (prices) => set({ prices }),

  setWsConnected: (wsConnected) => set({ wsConnected }),

  setSelectedTicker: (selectedTicker) => set({ selectedTicker }),

  setSelectedInterval: (selectedInterval) => set({ selectedInterval }),

  handlePriceUpdate: (msg) =>
    set((s) => ({ prices: { ...s.prices, ...msg.data } })),
}))
