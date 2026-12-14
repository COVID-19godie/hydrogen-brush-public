import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  Award,
  Cpu,
  Flame,
  Pause,
  Play,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  Timer,
} from 'lucide-react'
import { trainingApi } from '../api'

function fmtDuration(sec) {
  if (!sec || sec <= 0) return '--'
  const s = Math.round(sec)
  if (s < 60) return `${s}秒`
  const m = Math.floor(s / 60)
  const r = s % 60
  if (m < 60) return `${m}分${r.toString().padStart(2, '0')}秒`
  const h = Math.floor(m / 60)
  return `${h}小时${m % 60}分`
}

function fmtClock(ts) {
  if (!ts || ts <= 0) return '--:--'
  const d = new Date(ts * 1000)
  return `${d.getHours().toString().padStart(2, '0')}:${d.getMinutes().toString().padStart(2, '0')}`
}

function fmtNum(v, digits = 4) {
  if (v === null || v === undefined || Number.isNaN(v)) return '--'
  return Number(v).toFixed(digits)
}

function applyEma(points, alpha) {
  if (!points.length || alpha <= 0) return points
  let ema = points[0].value
  return points.map((p, idx) => {
    ema = idx === 0 ? p.value : alpha * ema + (1 - alpha) * p.value
    return { ...p, value: ema, raw: p.value }
  })
}

function ProgressRing({ current, total }) {
  const pct = total > 0 ? Math.min(100, Math.round((current / total) * 100)) : 0
  const r = 24
  const c = 2 * Math.PI * r
  const offset = c - (pct / 100) * c
  return (
    <div className="relative w-14 h-14 shrink-0 flex items-center justify-center">
      <svg className="w-14 h-14 -rotate-90" viewBox="0 0 60 60">
        <circle cx="30" cy="30" r={r} fill="none" stroke="#f5f5f4" strokeWidth="6" />
        <circle
          cx="30"
          cy="30"
          r={r}
          fill="none"
          stroke="url(#amberRing)"
          strokeWidth="6"
          strokeLinecap="round"
          strokeDasharray={c}
          strokeDashoffset={offset}
          className="transition-all duration-500"
        />
        <defs>
          <linearGradient id="amberRing" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#f59e0b" />
            <stop offset="100%" stopColor="#ea580c" />
          </linearGradient>
        </defs>
      </svg>
      <span className="absolute text-xs font-bold text-stone-800 font-mono">{pct}%</span>
    </div>
  )
}

function LossChart({ title, subtitle, seriesList, smoothing }) {
  const [hoverStep, setHoverStep] = useState(null)
  const svgRef = useRef(null)

  const smoothedSeries = useMemo(
    () =>
      seriesList.map((s) => ({
        ...s,
        points: applyEma(s.data || [], smoothing),
      })),
    [seriesList, smoothing]
  )

  const allPts = smoothedSeries.flatMap((s) => s.points)
  if (!allPts.length) {
    return (
      <div className="rounded-2xl border border-stone-200 bg-white p-5 shadow-xs flex flex-col justify-center items-center h-64 text-stone-400 text-xs">
        <Activity className="w-6 h-6 mb-2 text-stone-300" />
        等待首轮指标写入…
      </div>
    )
  }

  const W = 560
  const H = 220
  const padL = 48
  const padR = 16
  const padT = 16
  const padB = 28

  const minStep = Math.min(...allPts.map((p) => p.step))
  const maxStep = Math.max(minStep + 1, ...allPts.map((p) => p.step))
  const minVal = Math.min(...allPts.map((p) => p.value))
  const maxVal = Math.max(...allPts.map((p) => p.value))
  const spanVal = Math.max(1e-6, maxVal - minVal)
  const yLo = Math.max(0, minVal - spanVal * 0.08)
  const yHi = maxVal + spanVal * 0.1

  const xOf = (step) => padL + ((step - minStep) / (maxStep - minStep)) * (W - padL - padR)
  const yOf = (val) => H - padB - ((val - yLo) / Math.max(1e-6, yHi - yLo)) * (H - padT - padB)

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => yLo + t * (yHi - yLo))
  const steps = Array.from(new Set(allPts.map((p) => p.step))).sort((a, b) => a - b)

  const handleMove = (e) => {
    if (!svgRef.current || !steps.length) return
    const rect = svgRef.current.getBoundingClientRect()
    const relX = ((e.clientX - rect.left) / rect.width) * W
    let best = steps[0]
    let bestDist = Infinity
    for (const st of steps) {
      const d = Math.abs(xOf(st) - relX)
      if (d < bestDist) {
        bestDist = d
        best = st
      }
    }
    setHoverStep(best)
  }

  return (
    <div className="rounded-2xl border border-stone-200 bg-white p-4 md:p-5 shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-stone-900">{title}</h3>
          <p className="text-[11px] text-stone-500">{subtitle}</p>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-[11px]">
          {smoothedSeries.map((s) => {
            const pt = hoverStep !== null
              ? s.points.find((p) => p.step === hoverStep)
              : s.points[s.points.length - 1]
            return (
              <span key={s.label} className="inline-flex items-center gap-1.5 font-mono text-stone-700">
                <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: s.color }} />
                <span>{s.label}:</span>
                <span className="font-semibold text-stone-900">{pt ? fmtNum(pt.value) : '--'}</span>
              </span>
            )
          })}
        </div>
      </div>

      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-52 select-none cursor-crosshair"
        onMouseMove={handleMove}
        onMouseLeave={() => setHoverStep(null)}
      >
        {yTicks.map((v, i) => {
          const y = yOf(v)
          return (
            <g key={i}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#f5f5f4" strokeWidth="1" />
              <text x={padL - 6} y={y + 3} textAnchor="end" fontSize="10" fill="#78716c" fontFamily="monospace">
                {v >= 10 ? v.toFixed(1) : v.toFixed(3)}
              </text>
            </g>
          )
        })}

        {smoothedSeries.map((s) => {
          if (!s.points.length) return null
          const d = s.points
            .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${xOf(p.step).toFixed(1)} ${yOf(p.value).toFixed(1)}`)
            .join(' ')
          const last = s.points[s.points.length - 1]
          return (
            <g key={s.label}>
              <path d={d} fill="none" stroke={s.color} strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
              <circle cx={xOf(last.step)} cy={yOf(last.value)} r="3.5" fill={s.color} stroke="#ffffff" strokeWidth="1.5" />
            </g>
          )
        })}

        {hoverStep !== null && (
          <g>
            <line
              x1={xOf(hoverStep)}
              y1={padT}
              x2={xOf(hoverStep)}
              y2={H - padB}
              stroke="#d6d3d1"
              strokeDasharray="3 3"
            />
            <text
              x={xOf(hoverStep)}
              y={H - 8}
              textAnchor="middle"
              fontSize="10"
              fill="#44403c"
              fontFamily="monospace"
            >
              第 {hoverStep} 轮
            </text>
          </g>
        )}
      </svg>
    </div>
  )
}

function SampleInspector({ imageUrl, epoch }) {
  const [sampleIdx, setSampleIdx] = useState(0)
  const [sampleCount, setSampleCount] = useState(6)
  const [viewMode, setViewMode] = useState('swipe') // 'swipe' | 'triptych'
  const [swipePair, setSwipePair] = useState('gt_pred') // 'gt_pred' | 'bef_pred'
  const [swipePos, setSwipePos] = useState(50)
  const [showHeat, setShowHeat] = useState(true)

  const imgRef = useRef(null)
  const swipeCanvasRef = useRef(null)
  const befCanvasRef = useRef(null)
  const gtCanvasRef = useRef(null)
  const predCanvasRef = useRef(null)
  const heatCanvasRef = useRef(null)

  const [loadedSrc, setLoadedSrc] = useState('')
  const tileSizeRef = useRef(64)

  useEffect(() => {
    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => {
      imgRef.current = img
      const pad = 2
      const tile = Math.max(32, Math.round((img.width - pad * 2) / 3))
      tileSizeRef.current = tile
      const rows = Math.max(1, Math.round((img.height + pad) / (tile + pad)))
      setSampleCount(rows)
      if (sampleIdx >= rows) setSampleIdx(0)
      setLoadedSrc(imageUrl + '#' + rows + '#' + tile)
    }
    img.src = imageUrl
  }, [imageUrl])

  useEffect(() => {
    const img = imgRef.current
    if (!img) return
    const tile = tileSizeRef.current
    const pad = 2
    const sy = sampleIdx * (tile + pad)
    const sxBef = 0
    const sxGt = tile + pad
    const sxPred = (tile + pad) * 2

    // Offscreen helper to read RGB pixels for 3x error heatmap
    const readTile = (sx) => {
      const c = document.createElement('canvas')
      c.width = tile
      c.height = tile
      const ctx = c.getContext('2d')
      ctx.drawImage(img, sx, sy, tile, tile, 0, 0, tile, tile)
      return { canvas: c, data: ctx.getImageData(0, 0, tile, tile).data }
    }

    const bef = readTile(sxBef)
    const gt = readTile(sxGt)
    const pred = readTile(sxPred)

    if (viewMode === 'swipe' && swipeCanvasRef.current) {
      const c = swipeCanvasRef.current
      const ctx = c.getContext('2d')
      ctx.imageSmoothingEnabled = false
      const leftSrc = swipePair === 'gt_pred' ? gt.canvas : bef.canvas
      const splitX = Math.round((swipePos / 100) * c.width)
      ctx.clearRect(0, 0, c.width, c.height)
      ctx.drawImage(pred.canvas, 0, 0, c.width, c.height)
      if (splitX > 0) {
        ctx.save()
        ctx.beginPath()
        ctx.rect(0, 0, splitX, c.height)
        ctx.clip()
        ctx.drawImage(leftSrc, 0, 0, c.width, c.height)
        ctx.restore()
      }
    }

    const drawTo = (ref, srcCanvas) => {
      if (!ref.current) return
      const ctx = ref.current.getContext('2d')
      ctx.imageSmoothingEnabled = false
      ctx.clearRect(0, 0, ref.current.width, ref.current.height)
      ctx.drawImage(srcCanvas, 0, 0, ref.current.width, ref.current.height)
    }
    drawTo(befCanvasRef, bef.canvas)
    drawTo(gtCanvasRef, gt.canvas)
    drawTo(predCanvasRef, pred.canvas)

    if (showHeat && heatCanvasRef.current) {
      const hc = document.createElement('canvas')
      hc.width = tile
      hc.height = tile
      const hctx = hc.getContext('2d')
      const out = hctx.createImageData(tile, tile)
      for (let i = 0; i < gt.data.length; i += 4) {
        const dr = Math.abs(gt.data[i] - pred.data[i])
        const dg = Math.abs(gt.data[i + 1] - pred.data[i + 1])
        const db = Math.abs(gt.data[i + 2] - pred.data[i + 2])
        const err = Math.min(255, Math.round(((dr + dg + db) / 3) * 3.0))
        // Bright warm studio heatmap: light cream -> amber -> crimson
        out.data[i] = 255
        out.data[i + 1] = Math.max(40, 245 - Math.round(err * 0.85))
        out.data[i + 2] = Math.max(30, 235 - err)
        out.data[i + 3] = 255
      }
      hctx.putImageData(out, 0, 0)
      drawTo(heatCanvasRef, hc)
    }
  }, [loadedSrc, sampleIdx, viewMode, swipePair, swipePos, showHeat])

  const handleSwipeDrag = (e) => {
    if (e.buttons !== 1 && e.type !== 'click') return
    const rect = e.currentTarget.getBoundingClientRect()
    const pct = Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100))
    setSwipePos(pct)
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 flex-wrap">
          <span className="text-xs text-stone-500 mr-1">对比样本：</span>
          {Array.from({ length: sampleCount }, (_, i) => (
            <button
              key={i}
              onClick={() => setSampleIdx(i)}
              className={`px-2.5 py-1 rounded-lg text-xs font-mono transition-colors ${
                sampleIdx === i
                  ? 'bg-amber-600 text-white shadow-xs'
                  : 'bg-stone-100 text-stone-700 hover:bg-stone-200'
              }`}
            >
              #{i + 1}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-lg bg-stone-100 p-0.5 border border-stone-200 text-xs">
            <button
              onClick={() => setViewMode('swipe')}
              className={`px-2.5 py-1 rounded-md font-medium transition-colors ${
                viewMode === 'swipe' ? 'bg-white text-stone-900 shadow-xs' : 'text-stone-600'
              }`}
            >
              卷帘对比
            </button>
            <button
              onClick={() => setViewMode('triptych')}
              className={`px-2.5 py-1 rounded-md font-medium transition-colors ${
                viewMode === 'triptych' ? 'bg-white text-stone-900 shadow-xs' : 'text-stone-600'
              }`}
            >
              四联平铺
            </button>
          </div>
          <button
            onClick={() => setShowHeat((v) => !v)}
            className={`px-2.5 py-1.5 rounded-lg text-xs border transition-colors ${
              showHeat
                ? 'bg-rose-50 text-rose-700 border-rose-200 font-medium'
                : 'bg-stone-50 text-stone-600 border-stone-200'
            }`}
          >
            3x 误差热力图
          </button>
        </div>
      </div>

      {viewMode === 'swipe' ? (
        <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-start">
          <div className="md:col-span-7 flex flex-col items-center bg-[#FAF9F6] rounded-xl border border-stone-200 p-4">
            <div className="flex items-center justify-between w-full max-w-[320px] mb-2 text-xs">
              <span className="font-medium text-stone-700">
                左侧：{swipePair === 'gt_pred' ? '真实目标 (GT)' : '初始画布 (Before)'}
              </span>
              <button
                onClick={() => setSwipePair((p) => (p === 'gt_pred' ? 'bef_pred' : 'gt_pred'))}
                className="text-amber-700 hover:text-amber-900 underline"
              >
                切换左侧图
              </button>
              <span className="font-medium text-amber-700">右侧：第 {epoch} 轮预测</span>
            </div>

            <div
              className="relative w-[320px] h-[320px] rounded-xl overflow-hidden border border-stone-300 shadow-sm cursor-ew-resize select-none"
              onMouseMove={handleSwipeDrag}
              onClick={handleSwipeDrag}
            >
              <canvas ref={swipeCanvasRef} width={320} height={320} className="w-full h-full block" />
              <div
                className="absolute inset-y-0 w-0.5 bg-white shadow-[0_0_8px_rgba(0,0,0,0.45)] pointer-events-none"
                style={{ left: `${swipePos}%` }}
              >
                <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-7 h-7 rounded-full bg-white border-2 border-amber-500 shadow flex items-center justify-center text-[10px] font-bold text-amber-700">
                  ⇄
                </div>
              </div>
            </div>
            <p className="text-[11px] text-stone-500 mt-2">在画布上左右拖动或点击，对比模型预测与目标差距</p>
          </div>

          <div className="md:col-span-5 grid grid-cols-2 gap-3">
            <div className="bg-[#FAF9F6] rounded-xl border border-stone-200 p-2.5 text-center">
              <div className="text-[11px] font-medium text-stone-600 mb-1.5">初始底图 (Before)</div>
              <canvas ref={befCanvasRef} width={160} height={160} className="w-full aspect-square rounded-lg border border-stone-200" />
            </div>
            <div className="bg-[#FAF9F6] rounded-xl border border-stone-200 p-2.5 text-center">
              <div className="text-[11px] font-medium text-stone-600 mb-1.5">真实目标 (Target)</div>
              <canvas ref={gtCanvasRef} width={160} height={160} className="w-full aspect-square rounded-lg border border-stone-200" />
            </div>
            <div className="bg-[#FAF9F6] rounded-xl border border-amber-200 p-2.5 text-center">
              <div className="text-[11px] font-medium text-amber-700 mb-1.5">模型预测 (Pred)</div>
              <canvas ref={predCanvasRef} width={160} height={160} className="w-full aspect-square rounded-lg border border-amber-200" />
            </div>
            {showHeat && (
              <div className="bg-[#FAF9F6] rounded-xl border border-rose-200 p-2.5 text-center">
                <div className="text-[11px] font-medium text-rose-700 mb-1.5">3x 误差热力图</div>
                <canvas ref={heatCanvasRef} width={160} height={160} className="w-full aspect-square rounded-lg border border-rose-200" />
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className={`grid gap-3 ${showHeat ? 'grid-cols-2 md:grid-cols-4' : 'grid-cols-3'}`}>
          <div className="bg-[#FAF9F6] rounded-xl border border-stone-200 p-3 text-center">
            <div className="text-xs font-medium text-stone-700 mb-2">初始底图 (Before)</div>
            <canvas ref={befCanvasRef} width={224} height={224} className="w-full aspect-square rounded-lg border border-stone-200" />
          </div>
          <div className="bg-[#FAF9F6] rounded-xl border border-stone-200 p-3 text-center">
            <div className="text-xs font-medium text-stone-700 mb-2">真实目标 (Target)</div>
            <canvas ref={gtCanvasRef} width={224} height={224} className="w-full aspect-square rounded-lg border border-stone-200" />
          </div>
          <div className="bg-[#FAF9F6] rounded-xl border border-amber-200 p-3 text-center">
            <div className="text-xs font-medium text-amber-800 mb-2">第 {epoch} 轮预测 (Pred)</div>
            <canvas ref={predCanvasRef} width={224} height={224} className="w-full aspect-square rounded-lg border border-amber-200" />
          </div>
          {showHeat && (
            <div className="bg-[#FAF9F6] rounded-xl border border-rose-200 p-3 text-center">
              <div className="text-xs font-medium text-rose-700 mb-2">3x 误差热力图</div>
              <canvas ref={heatCanvasRef} width={224} height={224} className="w-full aspect-square rounded-lg border border-rose-200" />
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default function TrainingView({ onError }) {
  const [runs, setRuns] = useState([])
  const [selectedRun, setSelectedRun] = useState('')
  const [detail, setDetail] = useState(null)
  const [syncInfo, setSyncInfo] = useState({})
  const [autoPoll, setAutoPoll] = useState(true)
  const [smoothing, setSmoothing] = useState(0.35)
  const [activeEpochIdx, setActiveEpochIdx] = useState(-1)
  const [playing, setPlaying] = useState(false)
  const [followLatest, setFollowLatest] = useState(true)

  const knownRunsRef = useRef(new Set())

  const loadRuns = async (force = false) => {
    try {
      const res = await trainingApi.runs(true, force)
      const list = res.runs || []
      setRuns(list)
      setSyncInfo(res.sync || {})
      if (list.length) {
        const hasNew = list.some((r) => !knownRunsRef.current.has(r.name))
        knownRunsRef.current = new Set(list.map((r) => r.name))
        if (!selectedRun || (hasNew && res.sync?.win_running)) {
          setSelectedRun(list[0].name)
          setFollowLatest(true)
        }
      }
    } catch (e) {
      onError?.(e.message)
    }
  }

  const loadDetail = async (runName, force = false) => {
    if (!runName) return
    try {
      const res = await trainingApi.detail(runName, true, force)
      setDetail(res)
      setSyncInfo(res.sync || {})
      if (followLatest && res.image_steps?.length) {
        setActiveEpochIdx(res.image_steps.length - 1)
      }
    } catch (e) {
      onError?.(e.message)
    }
  }

  useEffect(() => {
    loadRuns(true)
  }, [])

  useEffect(() => {
    if (selectedRun) loadDetail(selectedRun, false)
  }, [selectedRun])

  useEffect(() => {
    if (!autoPoll) return undefined
    const timer = setInterval(() => {
      loadRuns(false)
      if (selectedRun) loadDetail(selectedRun, false)
    }, 15000)
    return () => clearInterval(timer)
  }, [autoPoll, selectedRun, followLatest])

  const imageSteps = detail?.image_steps || []
  useEffect(() => {
    if (!playing || imageSteps.length < 2) return undefined
    const timer = setInterval(() => {
      setActiveEpochIdx((idx) => {
        const cur = idx < 0 ? imageSteps.length - 1 : idx
        if (cur + 1 >= imageSteps.length) {
          setPlaying(false)
          return cur
        }
        return cur + 1
      })
    }, 700)
    return () => clearInterval(timer)
  }, [playing, imageSteps.length])

  const summary = detail?.summary || {}
  const scalars = detail?.scalars || {}
  const currentStep =
    imageSteps.length > 0
      ? imageSteps[Math.max(0, Math.min(activeEpochIdx < 0 ? imageSteps.length - 1 : activeEpochIdx, imageSteps.length - 1))]
      : 0
  const isNewRecord = summary.latest_epoch && summary.best_epoch === summary.latest_epoch
  const lastPixel = scalars['loss/pixel']?.slice(-1)[0]?.value
  const lastGrad = scalars['loss/grad']?.slice(-1)[0]?.value

  return (
    <div className="max-w-7xl mx-auto space-y-5">
      {/* Top Control Bar */}
      <div className="rounded-2xl border border-stone-200 bg-white p-4 shadow-xs flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center justify-center w-8 h-8 rounded-xl bg-amber-100 text-amber-700">
              <Flame className="w-4 h-4" />
            </span>
            <div>
              <div className="text-sm font-semibold text-stone-900">Win 算力节点实时训练监控</div>
              <div className="text-[11px] text-stone-500 flex items-center gap-2">
                {syncInfo.win_running ? (
                  <span className="inline-flex items-center gap-1 text-emerald-700 font-medium">
                    <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
                    RTX 5060 训练进行中
                  </span>
                ) : (
                  <span className="text-stone-500">当前无进行中任务（查看历史记录）</span>
                )}
                {syncInfo.host && <span className="font-mono text-stone-400">· {syncInfo.host}</span>}
                {syncInfo.last_error && <span className="text-rose-600">· {syncInfo.last_error}</span>}
              </div>
            </div>
          </div>

          {runs.length > 0 && (
            <select
              value={selectedRun}
              onChange={(e) => {
                setSelectedRun(e.target.value)
                setFollowLatest(true)
              }}
              className="px-3 py-1.5 rounded-xl border border-stone-200 bg-[#FAF9F6] text-xs font-medium text-stone-800 focus:outline-none focus:ring-2 focus:ring-amber-400"
            >
              {runs.map((r) => (
                <option key={r.name} value={r.name}>
                  {r.name}（第 {r.latest_epoch || 0} 轮 · 最优 {fmtNum(r.best_loss)}）
                </option>
              ))}
            </select>
          )}
        </div>

        <div className="flex items-center gap-2">
          <label className="inline-flex items-center gap-1.5 text-xs text-stone-600 cursor-pointer select-none px-2.5 py-1.5 rounded-xl bg-stone-50 border border-stone-200">
            <input
              type="checkbox"
              checked={autoPoll}
              onChange={(e) => setAutoPoll(e.target.checked)}
              className="accent-amber-600"
            />
            15秒自动同步
          </label>
          <button
            onClick={() => (selectedRun ? loadDetail(selectedRun, true) : loadRuns(true))}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium bg-amber-600 text-white hover:bg-amber-700 transition-colors shadow-xs"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${syncInfo.syncing ? 'animate-spin' : ''}`} />
            {syncInfo.syncing ? '同步中…' : '立即同步'}
          </button>
        </div>
      </div>

      {/* 4 Pulse Status Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-2xl border border-stone-200 bg-white p-4 shadow-xs flex items-center gap-3.5">
          <ProgressRing current={summary.latest_epoch || 0} total={summary.total_epochs || 40} />
          <div className="min-w-0 flex-1">
            <div className="flex items-center justify-between text-xs text-stone-500">
              <span>当前训练进度</span>
              <span className="font-mono text-[11px] text-stone-400">
                {summary.recent_epoch_s || summary.avg_epoch_s || '--'}s/轮
              </span>
            </div>
            <div className="text-base font-bold text-stone-900 font-mono">
              第 {summary.latest_epoch || 0} / {summary.total_epochs || 40} 轮
            </div>
            <div className="grid grid-cols-2 gap-x-2 gap-y-0.5 text-[11px] text-stone-500 mt-1 whitespace-nowrap">
              <span>已用:<strong className="text-stone-800 font-mono ml-0.5">{fmtDuration(summary.elapsed_s)}</strong></span>
              <span>总计:<strong className="text-stone-800 font-mono ml-0.5">{fmtDuration(summary.expected_total_s)}</strong></span>
              <span>剩余:<strong className="text-amber-700 font-mono ml-0.5">{fmtDuration(summary.eta_s)}</strong></span>
              <span className="inline-flex items-center gap-0.5">
                <Timer className="w-3 h-3 text-amber-600 shrink-0" />
                <strong className="text-emerald-700 font-mono">{fmtClock(summary.eta_finish_ts)}</strong>完成
              </span>
            </div>
          </div>
        </div>

        <div className="rounded-2xl border border-stone-200 bg-white p-4 shadow-xs flex items-start justify-between">
          <div>
            <div className="text-xs text-stone-500 flex items-center gap-1.5">
              最优验证损失
              {isNewRecord && (
                <span className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-100 text-emerald-700 border border-emerald-200 animate-pulse">
                  <Sparkles className="w-2.5 h-2.5" />
                  新纪录
                </span>
              )}
            </div>
            <div className="text-2xl font-bold text-stone-900 font-mono mt-1">{fmtNum(summary.best_loss)}</div>
            <div className="text-[11px] text-stone-500 mt-0.5">
              出现在第 {summary.best_epoch || '--'} 轮 · 当前验证 {fmtNum(summary.latest_val_loss)}
            </div>
          </div>
          <span className="p-2 rounded-xl bg-emerald-50 text-emerald-600">
            <Award className="w-5 h-5" />
          </span>
        </div>

        <div className="rounded-2xl border border-stone-200 bg-white p-4 shadow-xs">
          <div className="text-xs text-stone-500">像素 & 边缘梯度误差</div>
          <div className="mt-1.5 flex items-baseline gap-3">
            <div>
              <span className="text-[11px] text-stone-500">像素 L1 </span>
              <span className="text-lg font-bold text-indigo-700 font-mono">{fmtNum(lastPixel)}</span>
            </div>
            <div>
              <span className="text-[11px] text-stone-500">梯度 </span>
              <span className="text-lg font-bold text-amber-700 font-mono">{fmtNum(lastGrad)}</span>
            </div>
          </div>
          <div className="text-[11px] text-stone-500 mt-1 font-mono">
            学习率 LR: {summary.latest_lr ? summary.latest_lr.toExponential(2) : '--'}
          </div>
        </div>

        <div className="rounded-2xl border border-stone-200 bg-white p-4 shadow-xs">
          <div className="flex items-center justify-between text-xs text-stone-500">
            <span>RTX 5060 显存峰值</span>
            <Cpu className="w-4 h-4 text-stone-400" />
          </div>
          <div className="text-xl font-bold text-stone-900 font-mono mt-1">
            {summary.peak_memory_mb ? `${Math.round(summary.peak_memory_mb)} MB` : '--'}
          </div>
          <div className="w-full h-2 rounded-full bg-stone-100 mt-2 overflow-hidden">
            <div
              className="h-full rounded-full bg-gradient-to-r from-amber-400 to-orange-500 transition-all duration-500"
              style={{ width: `${Math.min(100, Math.round(((summary.peak_memory_mb || 0) / 8192) * 100))}%` }}
            />
          </div>
          <div className="text-[11px] text-stone-400 mt-1">8192 MB 显存上限参考</div>
        </div>
      </div>

      {/* Interactive Loss Curves */}
      <div className="space-y-3">
        <div className="flex items-center justify-end gap-2 text-xs text-stone-600">
          <SlidersHorizontal className="w-3.5 h-3.5 text-stone-400" />
          <span>曲线平滑度：</span>
          <input
            type="range"
            min="0"
            max="0.8"
            step="0.05"
            value={smoothing}
            onChange={(e) => setSmoothing(parseFloat(e.target.value))}
            className="w-28 accent-amber-600"
          />
          <span className="font-mono w-8">{smoothing.toFixed(2)}</span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <LossChart
            title="总损失曲线（训练集 vs 验证集）"
            subtitle="越低越好 · 悬停可查看每一轮精确数值"
            smoothing={smoothing}
            seriesList={[
              { label: '训练损失', color: '#d97706', data: scalars['loss/train'] || [] },
              { label: '验证损失', color: '#059669', data: scalars['loss/val'] || [] },
            ]}
          />
          <LossChart
            title="分项监督损失（像素 / 梯度 / 参数）"
            subtitle="直观观测色彩还原（像素）与轮廓锐度（梯度）收敛趋势"
            smoothing={smoothing}
            seriesList={[
              { label: '像素 L1', color: '#4f46e5', data: scalars['loss/pixel'] || [] },
              { label: '梯度 L1', color: '#ea580c', data: scalars['loss/grad'] || [] },
              { label: '参数 L1', color: '#0891b2', data: scalars['loss/param'] || [] },
            ]}
          />
        </div>
      </div>

      {/* Painting Evolution Theater */}
      <div className="rounded-2xl border border-stone-200 bg-white p-4 md:p-5 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-stone-100 pb-3">
          <div>
            <h3 className="text-sm font-semibold text-stone-900">AI 学画画演变剧场</h3>
            <p className="text-[11px] text-stone-500">拖动时间轴或点击自动播放，查看每一轮笔触从模糊到精准的进化过程</p>
          </div>

          {imageSteps.length > 0 && (
            <div className="flex flex-wrap items-center gap-2.5">
              <button
                onClick={() => {
                  setFollowLatest(false)
                  setPlaying((p) => {
                    if (!p && (activeEpochIdx < 0 || activeEpochIdx >= imageSteps.length - 1)) {
                      setActiveEpochIdx(0)
                    }
                    return !p
                  })
                }}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium bg-stone-900 text-white hover:bg-stone-800 transition-colors"
              >
                {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                {playing ? '暂停演变' : '自动播放演变'}
              </button>

              <div className="flex items-center gap-2 bg-[#FAF9F6] px-3 py-1.5 rounded-xl border border-stone-200">
                <span className="text-xs text-stone-600 font-mono">第 {currentStep} 轮</span>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, imageSteps.length - 1)}
                  value={activeEpochIdx < 0 ? imageSteps.length - 1 : activeEpochIdx}
                  onChange={(e) => {
                    setFollowLatest(false)
                    setPlaying(false)
                    setActiveEpochIdx(parseInt(e.target.value, 10))
                  }}
                  className="w-32 md:w-44 accent-amber-600"
                />
                <button
                  onClick={() => {
                    setPlaying(false)
                    setFollowLatest(true)
                    setActiveEpochIdx(imageSteps.length - 1)
                  }}
                  className={`text-[11px] px-2 py-0.5 rounded-md border ${
                    followLatest
                      ? 'bg-amber-100 text-amber-800 border-amber-300 font-medium'
                      : 'bg-white text-stone-600 border-stone-200'
                  }`}
                >
                  最新
                </button>
              </div>
            </div>
          )}
        </div>

        {imageSteps.length > 0 ? (
          <SampleInspector
            imageUrl={trainingApi.imageUrl(selectedRun, currentStep)}
            epoch={currentStep}
          />
        ) : (
          <div className="py-14 text-center text-stone-400 text-xs">
            当前实验暂无渲染对比图（等待第 1 轮完成并同步后自动显示）
          </div>
        )}
      </div>
    </div>
  )
}
