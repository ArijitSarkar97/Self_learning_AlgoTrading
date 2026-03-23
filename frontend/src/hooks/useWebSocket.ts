import { useEffect, useRef } from 'react'
import { useAppStore } from '../store'
import type { PriceUpdate } from '../types'

export function useWebSocket() {
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const { setWsConnected, handlePriceUpdate } = useAppStore()

  useEffect(() => {
    function connect() {
      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      const ws = new WebSocket(`${protocol}//${window.location.host}/ws/prices`)
      wsRef.current = ws

      ws.onopen = () => setWsConnected(true)

      ws.onmessage = (e) => {
        try {
          const msg = JSON.parse(e.data) as PriceUpdate
          if (msg.type === 'price_update') handlePriceUpdate(msg)
        } catch {
          // ignore parse errors
        }
      }

      ws.onclose = () => {
        setWsConnected(false)
        reconnectRef.current = setTimeout(connect, 3000)
      }

      ws.onerror = () => ws.close()
    }

    connect()

    return () => {
      if (reconnectRef.current) clearTimeout(reconnectRef.current)
      wsRef.current?.close()
    }
  }, [setWsConnected, handlePriceUpdate])
}
