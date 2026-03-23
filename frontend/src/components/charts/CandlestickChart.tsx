import { useEffect, useRef, useMemo } from 'react'
import {
  createChart,
  ColorType,
  CrosshairMode,
  type IChartApi,
  type ISeriesApi,
  type CandlestickData,
  type HistogramData,
  type LineData,
  type Time,
  type SeriesMarker,
} from 'lightweight-charts'
import type { HistoryBar } from '../../types'
import type { SignalMarker } from '../../api/endpoints'

// ── Indicator computation helpers ─────────────────────────────────

function computeEMA(data: HistoryBar[], period: number): LineData[] {
  const k = 2 / (period + 1)
  let ema = 0
  const result: LineData[] = []
  data.forEach((b, i) => {
    if (i === 0) ema = b.close
    else ema = b.close * k + ema * (1 - k)
    if (i >= period - 1) result.push({ time: b.time as Time, value: ema })
  })
  return result
}

function computeRSI(data: HistoryBar[], period: number): LineData[] {
  const result: LineData[] = []
  let avgGain = 0, avgLoss = 0
  for (let i = 1; i < data.length; i++) {
    const change = data[i].close - data[i - 1].close
    const gain = change > 0 ? change : 0
    const loss = change < 0 ? -change : 0
    if (i <= period) {
      avgGain += gain / period
      avgLoss += loss / period
      if (i === period) {
        const rs = avgGain / (avgLoss + 1e-10)
        result.push({ time: data[i].time as Time, value: 100 - 100 / (1 + rs) })
      }
    } else {
      avgGain = (avgGain * (period - 1) + gain) / period
      avgLoss = (avgLoss * (period - 1) + loss) / period
      const rs = avgGain / (avgLoss + 1e-10)
      result.push({ time: data[i].time as Time, value: 100 - 100 / (1 + rs) })
    }
  }
  return result
}

function computeBB(data: HistoryBar[], period: number, std: number) {
  const upper: LineData[] = []
  const lower: LineData[] = []
  const mid: LineData[] = []
  for (let i = period - 1; i < data.length; i++) {
    let sum = 0
    for (let j = i - period + 1; j <= i; j++) sum += data[j].close
    const mean = sum / period
    let sqSum = 0
    for (let j = i - period + 1; j <= i; j++) sqSum += (data[j].close - mean) ** 2
    const stdDev = Math.sqrt(sqSum / period)
    const t = data[i].time as Time
    upper.push({ time: t, value: mean + std * stdDev })
    lower.push({ time: t, value: mean - std * stdDev })
    mid.push({ time: t, value: mean })
  }
  return { upper, lower, mid }
}

function computeMomentum(data: HistoryBar[], period: number): LineData[] {
  const result: LineData[] = []
  for (let i = period; i < data.length; i++) {
    const prev = data[i - period].close
    if (prev === 0) continue
    result.push({ time: data[i].time as Time, value: ((data[i].close - prev) / prev) * 100 })
  }
  return result
}

// ── Chart component ──────────────────────────────────────────────

interface Props {
  data: HistoryBar[]
  markers?: SignalMarker[]
  activeTypes?: string[]  // e.g. ["ema_cross", "bb", "rsi", "macd", "momentum"]
  height?: number
}

export function CandlestickChart({ data, markers, activeTypes, height = 380 }: Props) {
  const containerRef = useRef<HTMLDivElement>(null)
  const chartRef = useRef<IChartApi | null>(null)
  const candleRef = useRef<ISeriesApi<'Candlestick'> | null>(null)
  const volRef = useRef<ISeriesApi<'Histogram'> | null>(null)
  const overlayRefs = useRef<ISeriesApi<'Line'>[]>([])
  const tradeLineRefs = useRef<ISeriesApi<'Line'>[]>([])

  // Stable string key for activeTypes to avoid unnecessary re-renders
  const typesKey = useMemo(() => {
    if (!activeTypes || activeTypes.length === 0) return 'ema_cross'
    return [...activeTypes].sort().join(',')
  }, [activeTypes])

  // Determine which indicator categories are active
  const types = useMemo(() => {
    return new Set(typesKey.split(','))
  }, [typesKey])

  // Create chart once
  useEffect(() => {
    if (!containerRef.current) return

    const chart = createChart(containerRef.current, {
      width: containerRef.current.clientWidth,
      height,
      layout: {
        background: { type: ColorType.Solid, color: '#141c2e' },
        textColor: '#8892a4',
      },
      grid: {
        vertLines: { color: '#1e2a42' },
        horzLines: { color: '#1e2a42' },
      },
      crosshair: { mode: CrosshairMode.Normal },
      rightPriceScale: { borderColor: '#1e2a42' },
      timeScale: {
        borderColor: '#1e2a42',
        timeVisible: true,
        secondsVisible: false,
      },
    })
    chartRef.current = chart

    const candleSeries = chart.addCandlestickSeries({
      upColor: '#00d084',
      downColor: '#ff4d4f',
      borderUpColor: '#00d084',
      borderDownColor: '#ff4d4f',
      wickUpColor: '#00d084',
      wickDownColor: '#ff4d4f',
    })
    candleRef.current = candleSeries

    const volSeries = chart.addHistogramSeries({
      color: '#00d4aa40',
      priceFormat: { type: 'volume' },
      priceScaleId: 'vol',
    })
    chart.priceScale('vol').applyOptions({ scaleMargins: { top: 0.8, bottom: 0 } })
    volRef.current = volSeries

    const ro = new ResizeObserver(() => {
      if (containerRef.current) chart.resize(containerRef.current.clientWidth, height)
    })
    ro.observe(containerRef.current)

    return () => {
      ro.disconnect()
      chart.remove()
      chartRef.current = null
      candleRef.current = null
      overlayRefs.current = []
      tradeLineRefs.current = []
    }
  }, [height])

  // Update data + overlays based on active strategy types
  useEffect(() => {
    const chart = chartRef.current
    if (!chart || !data.length) return

    // Set candle + volume data
    const candles: CandlestickData[] = []
    const vols: HistogramData[] = []
    data.forEach((b) => {
      candles.push({ time: b.time as Time, open: b.open, high: b.high, low: b.low, close: b.close })
      vols.push({ time: b.time as Time, value: b.volume, color: b.close >= b.open ? '#00d08440' : '#ff4d4f40' })
    })
    candleRef.current?.setData(candles)
    volRef.current?.setData(vols)

    // Remove old overlays safely
    for (const s of overlayRefs.current) {
      try { chart.removeSeries(s) } catch (e) { /* already removed or chart disposed */ }
    }
    overlayRefs.current = []

    const newOverlays: ISeriesApi<'Line'>[] = []

    // ── EMA overlays (from ema_cross, ema_rsi, macd_bb, triple) ──
    const hasEMA = types.has('ema_cross') || types.has('ema_rsi') || types.has('triple')
    if (hasEMA) {
      const ema9 = chart.addLineSeries({ color: '#00d4aa', lineWidth: 1, priceLineVisible: false, title: 'EMA9' })
      const ema21 = chart.addLineSeries({ color: '#ffa940', lineWidth: 1, priceLineVisible: false, title: 'EMA21' })
      ema9.setData(computeEMA(data, 9))
      ema21.setData(computeEMA(data, 21))
      newOverlays.push(ema9, ema21)

      // Also show EMA50 if triple or longer crossovers are active
      if (types.has('triple')) {
        const ema50 = chart.addLineSeries({ color: '#60a5fa', lineWidth: 1, priceLineVisible: false, title: 'EMA50', lineStyle: 2 })
        ema50.setData(computeEMA(data, 50))
        newOverlays.push(ema50)
      }
    }

    // Show longer EMAs if MACD-type strategies are active (but no ema_cross)
    const hasMACDonly = (types.has('macd') || types.has('macd_bb')) && !hasEMA
    if (hasMACDonly) {
      const ema12 = chart.addLineSeries({ color: '#00d4aa', lineWidth: 1, priceLineVisible: false, title: 'EMA12' })
      const ema26 = chart.addLineSeries({ color: '#ffa940', lineWidth: 1, priceLineVisible: false, title: 'EMA26' })
      ema12.setData(computeEMA(data, 12))
      ema26.setData(computeEMA(data, 26))
      newOverlays.push(ema12, ema26)
    }

    // ── Bollinger Bands ──
    if (types.has('bb') || types.has('macd_bb')) {
      const bb = computeBB(data, 20, 2.0)
      const upper = chart.addLineSeries({ color: '#a78bfa', lineWidth: 1, priceLineVisible: false, lineStyle: 2, title: 'BB Upper' })
      const mid = chart.addLineSeries({ color: '#60a5fa80', lineWidth: 1, priceLineVisible: false, lineStyle: 1, title: 'BB Mid' })
      const lower = chart.addLineSeries({ color: '#a78bfa', lineWidth: 1, priceLineVisible: false, lineStyle: 2, title: 'BB Lower' })
      upper.setData(bb.upper)
      mid.setData(bb.mid)
      lower.setData(bb.lower)
      newOverlays.push(upper, mid, lower)
    }

    // ── RSI (sub-pane) ──
    if (types.has('rsi') || types.has('ema_rsi') || types.has('triple')) {
      const rsiData = computeRSI(data, 14)
      const rsiLine = chart.addLineSeries({
        color: '#f472b6', lineWidth: 2, priceLineVisible: false,
        priceScaleId: 'rsi', title: 'RSI(14)',
      })
      chart.priceScale('rsi').applyOptions({ scaleMargins: { top: 0.75, bottom: 0.0 }, borderVisible: false })
      rsiLine.setData(rsiData)
      newOverlays.push(rsiLine)

      // OB/OS lines
      if (rsiData.length > 1) {
        const obLine = chart.addLineSeries({ color: '#ff4d4f50', lineWidth: 1, lineStyle: 2, priceLineVisible: false, priceScaleId: 'rsi' })
        const osLine = chart.addLineSeries({ color: '#00d08450', lineWidth: 1, lineStyle: 2, priceLineVisible: false, priceScaleId: 'rsi' })
        obLine.setData([{ time: rsiData[0].time, value: 70 }, { time: rsiData[rsiData.length - 1].time, value: 70 }])
        osLine.setData([{ time: rsiData[0].time, value: 30 }, { time: rsiData[rsiData.length - 1].time, value: 30 }])
        newOverlays.push(obLine, osLine)
      }
    }

    // ── Momentum (sub-pane) ──
    if (types.has('momentum')) {
      const momData = computeMomentum(data, 5)
      const momLine = chart.addLineSeries({
        color: '#34d399', lineWidth: 2, priceLineVisible: false,
        priceScaleId: 'mom', title: 'Mom(5)',
      })
      chart.priceScale('mom').applyOptions({ scaleMargins: { top: 0.8, bottom: 0.0 }, borderVisible: false })
      momLine.setData(momData)
      newOverlays.push(momLine)

      if (momData.length > 1) {
        const zeroLine = chart.addLineSeries({ color: '#8892a450', lineWidth: 1, lineStyle: 2, priceLineVisible: false, priceScaleId: 'mom' })
        zeroLine.setData([{ time: momData[0].time, value: 0 }, { time: momData[momData.length - 1].time, value: 0 }])
        newOverlays.push(zeroLine)
      }
    }

    overlayRefs.current = newOverlays
    chart.timeScale().fitContent()
  }, [data, typesKey])

  // Apply signal markers + SL/TP/Trailing lines with trade exit detection
  useEffect(() => {
    const chart = chartRef.current

    // Clean up previous trade lines
    for (const s of tradeLineRefs.current) {
      try { chart?.removeSeries(s) } catch (e) { /* already removed */ }
    }
    tradeLineRefs.current = []

    if (!candleRef.current || !markers || markers.length === 0) {
      candleRef.current?.setMarkers([])
      return
    }

    // Filter markers to only those within chart data time range
    const chartStart = data.length > 0 ? data[0].time : 0
    const chartEnd = data.length > 0 ? data[data.length - 1].time : Infinity
    const visible = markers
      .filter((m) => m.time >= chartStart && m.time <= chartEnd)
      .sort((a, b) => a.time - b.time)

    // Show BUY/SELL label on every arrow
    const chartMarkers: SeriesMarker<Time>[] = visible.map((m) => {
      const prob = m.win_probability ? ` ${(m.win_probability * 100).toFixed(0)}%` : ''
      return {
        time: m.time as Time,
        position: m.signal === 'BUY' ? 'belowBar' as const : 'aboveBar' as const,
        color: m.signal === 'BUY' ? '#00d084' : '#ff4d4f',
        shape: m.signal === 'BUY' ? 'arrowUp' as const : 'arrowDown' as const,
        text: `${m.signal}${prob}`,
      }
    })

    candleRef.current.setMarkers(chartMarkers)

    // Draw SL / TP / Trailing SL lines for ALL trades
    // Lines stop where price hits SL, TP, or trailing SL
    if (chart && visible.length > 0 && data.length > 0) {
      const lastTime = data[data.length - 1].time as Time

      // Build a time→candle lookup for exit detection
      const candleMap = new Map<number, { high: number; low: number; close: number; time: number }>()
      for (const bar of data) {
        candleMap.set(bar.time as number, bar)
      }
      // Sorted candle times for iteration
      const sortedTimes = data.map((b) => b.time as number).sort((a, b) => a - b)

      for (let si = 0; si < visible.length; si++) {
        const m = visible[si]
        if (!m.stop_loss || !m.target) continue

        const entryTime = m.time as number
        const isBuy = m.signal === 'BUY'
        const isLast = si === visible.length - 1

        // Max end time: next signal or chart end
        const maxEndTime = si < visible.length - 1
          ? visible[si + 1].time as number
          : lastTime as number

        // Walk candles to find where SL, TP, or trailing SL is hit
        let exitTime = maxEndTime
        let exitReason = ''
        let trailingSlValue = m.trailing_sl ?? m.stop_loss
        const trailPoints: { time: number; value: number }[] = [
          { time: entryTime, value: trailingSlValue },
        ]

        for (const t of sortedTimes) {
          if (t <= entryTime || t > maxEndTime) continue
          const bar = candleMap.get(t)
          if (!bar) continue

          // Update trailing SL (moves in favor of trade)
          if (m.atr && m.atr > 0) {
            const trailMult = 3.5
            if (isBuy) {
              const newTrail = bar.high - m.atr * trailMult
              if (newTrail > trailingSlValue) trailingSlValue = newTrail
            } else {
              const newTrail = bar.low + m.atr * trailMult
              if (newTrail < trailingSlValue) trailingSlValue = newTrail
            }
          }
          trailPoints.push({ time: t, value: Math.round(trailingSlValue * 100) / 100 })

          // Check exits
          if (isBuy) {
            if (bar.low <= m.stop_loss) {
              exitTime = t; exitReason = 'SL'; break
            }
            if (bar.low <= trailingSlValue && trailingSlValue > m.stop_loss) {
              exitTime = t; exitReason = 'Trail'; break
            }
            if (bar.high >= m.target) {
              exitTime = t; exitReason = 'TP'; break
            }
          } else {
            if (bar.high >= m.stop_loss) {
              exitTime = t; exitReason = 'SL'; break
            }
            if (bar.high >= trailingSlValue && trailingSlValue < m.stop_loss) {
              exitTime = t; exitReason = 'Trail'; break
            }
            if (bar.low <= m.target) {
              exitTime = t; exitReason = 'TP'; break
            }
          }
        }

        const endTime = exitTime as Time
        const startTime = entryTime as Time

        // Entry line (blue, thin)
        const entryLine = chart.addLineSeries({
          color: '#60a5fa',
          lineWidth: 1,
          lineStyle: 1,
          priceLineVisible: false,
          lastValueVisible: isLast && !exitReason,
          title: isLast && !exitReason ? `Entry ₹${m.price.toFixed(0)}` : '',
        })
        entryLine.setData([
          { time: startTime, value: m.price },
          { time: endTime, value: m.price },
        ])
        tradeLineRefs.current.push(entryLine)

        // SL line (red dashed)
        const slLine = chart.addLineSeries({
          color: '#ff4d4f',
          lineWidth: 1,
          lineStyle: 2,
          priceLineVisible: false,
          lastValueVisible: isLast && !exitReason,
          title: isLast && !exitReason ? `SL ₹${m.stop_loss.toFixed(0)}` : '',
        })
        slLine.setData([
          { time: startTime, value: m.stop_loss },
          { time: endTime, value: m.stop_loss },
        ])
        tradeLineRefs.current.push(slLine)

        // TP line (green dashed)
        const tpLine = chart.addLineSeries({
          color: '#00d084',
          lineWidth: 1,
          lineStyle: 2,
          priceLineVisible: false,
          lastValueVisible: isLast && !exitReason,
          title: isLast && !exitReason ? `TP ₹${m.target.toFixed(0)}` : '',
        })
        tpLine.setData([
          { time: startTime, value: m.target },
          { time: endTime, value: m.target },
        ])
        tradeLineRefs.current.push(tpLine)

        // Trailing SL line (yellow dotted) — show the dynamic trail path
        if (trailPoints.length > 1) {
          const trailLine = chart.addLineSeries({
            color: '#fbbf24',
            lineWidth: 1,
            lineStyle: 3,
            priceLineVisible: false,
            lastValueVisible: isLast && !exitReason,
            title: isLast && !exitReason ? `Trail ₹${trailingSlValue.toFixed(0)}` : '',
          })
          // Filter trail points up to exit time and deduplicate
          const filteredTrail = trailPoints
            .filter((p) => p.time <= (exitTime as number))
            .map((p) => ({ time: p.time as Time, value: p.value }))
          if (filteredTrail.length >= 2) {
            trailLine.setData(filteredTrail)
            tradeLineRefs.current.push(trailLine)
          }
        }

        // Add exit marker (X mark) if trade was closed by SL/TP/Trail
        if (exitReason) {
          const exitColor = exitReason === 'TP' ? '#00d084' : exitReason === 'Trail' ? '#fbbf24' : '#ff4d4f'
          const exitPrice = exitReason === 'TP' ? m.target
            : exitReason === 'Trail' ? trailingSlValue
            : m.stop_loss
          const exitLabel = exitReason === 'TP' ? '✓ TP Hit'
            : exitReason === 'Trail' ? '⊘ Trail Hit'
            : '✗ SL Hit'

          const exitLine = chart.addLineSeries({
            color: exitColor,
            lineWidth: 2,
            lineStyle: 0,
            priceLineVisible: false,
            lastValueVisible: false,
            crosshairMarkerVisible: false,
          })
          // Draw a short horizontal tick at exit point
          exitLine.setData([
            { time: endTime, value: exitPrice },
          ])
          // We can't add custom markers on line series, so add to chart markers
          chartMarkers.push({
            time: endTime,
            position: isBuy ? 'aboveBar' as const : 'belowBar' as const,
            color: exitColor,
            shape: 'circle' as const,
            text: exitLabel,
          })
        }
      }

      // Re-sort and re-apply all markers (original signals + exit markers)
      chartMarkers.sort((a, b) => (a.time as number) - (b.time as number))
      candleRef.current?.setMarkers(chartMarkers)
    }
  }, [markers, data])

  // Dynamic legend based on active types
  const legendItems = useMemo(() => {
    const items: { label: string; color: string }[] = []
    const hasEMA = types.has('ema_cross') || types.has('ema_rsi') || types.has('triple')
    const hasMACDonly = (types.has('macd') || types.has('macd_bb')) && !hasEMA

    if (hasEMA) {
      items.push({ label: 'EMA9', color: '#00d4aa' }, { label: 'EMA21', color: '#ffa940' })
      if (types.has('triple')) items.push({ label: 'EMA50', color: '#60a5fa' })
    }
    if (hasMACDonly) {
      items.push({ label: 'EMA12', color: '#00d4aa' }, { label: 'EMA26', color: '#ffa940' })
    }
    if (types.has('bb') || types.has('macd_bb')) {
      items.push({ label: 'BB', color: '#a78bfa' })
    }
    if (types.has('rsi') || types.has('ema_rsi') || types.has('triple')) {
      items.push({ label: 'RSI', color: '#f472b6' })
    }
    if (types.has('momentum')) {
      items.push({ label: 'Mom', color: '#34d399' })
    }
    if (items.length === 0) {
      items.push({ label: 'EMA9', color: '#00d4aa' }, { label: 'EMA21', color: '#ffa940' })
    }
    return items
  }, [types])

  return (
    <div>
      <div className="flex items-center gap-3 text-[11px] text-text-muted mb-2 flex-wrap">
        {legendItems.map((item) => (
          <span key={item.label} className="flex items-center gap-1">
            <span className="w-3 h-0.5 inline-block" style={{ backgroundColor: item.color }} />
            {item.label}
          </span>
        ))}
        <span className="flex items-center gap-1"><span className="text-[#00d084]">▲</span>BUY</span>
        <span className="flex items-center gap-1"><span className="text-[#ff4d4f]">▼</span>SELL</span>
        <span className="flex items-center gap-1"><span className="w-3 h-0.5 inline-block border-t border-dashed border-[#ff4d4f]" />SL</span>
        <span className="flex items-center gap-1"><span className="w-3 h-0.5 inline-block border-t border-dashed border-[#00d084]" />TP</span>
        <span className="flex items-center gap-1"><span className="w-3 h-0.5 inline-block border-t border-dotted border-[#fbbf24]" />Trail</span>
      </div>
      <div ref={containerRef} style={{ height }} className="w-full rounded-lg overflow-hidden" />
    </div>
  )
}
