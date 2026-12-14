import React, { useMemo, useState } from 'react'
import { Flame, ChevronDown, ChevronUp, X } from 'lucide-react'

const METRICS = [
  { key: 'ssim', label: 'SSIM ↑', higherBetter: true, format: (v) => v.toFixed(3) },
  { key: 'mae', label: 'MAE ↓', higherBetter: false, format: (v) => v.toFixed(2) },
  { key: 'hf_corr', label: 'HF ↑', higherBetter: true, format: (v) => v.toFixed(3) },
  { key: 'time_s', label: '耗时 ↓', higherBetter: false, format: (v) => `${v.toFixed(1)}s` },
]

export default function HeatmapMatrix({ runs, activeCell, onSelectCell }) {
  const [collapsed, setCollapsed] = useState(false)
  const [metricKey, setMetricKey] = useState('ssim')

  const metric = METRICS.find((m) => m.key === metricKey) || METRICS[0]

  const { commanders, genres, cells, minVal, maxVal } = useMemo(() => {
    const cmdCounts = new Map()
    const genreSet = new Set()
    const cellMap = new Map()

    for (const r of runs || []) {
      const cmd = r.commander || 'Unknown'
      const genre = r.genre || 'Unknown'
      cmdCounts.set(cmd, (cmdCounts.get(cmd) || 0) + 1)
      genreSet.add(genre)

      const val = r[metric.key]
      const key = `${cmd}__${genre}`
      if (!cellMap.has(key)) {
        cellMap.set(key, { commander: cmd, genre, runs: [], bestRun: null, bestVal: null })
      }
      const bucket = cellMap.get(key)
      bucket.runs.push(r)
      if (typeof val === 'number' && Number.isFinite(val)) {
        if (
          bucket.bestVal === null ||
          (metric.higherBetter ? val > bucket.bestVal : val < bucket.bestVal)
        ) {
          bucket.bestVal = val
          bucket.bestRun = r
        }
      }
    }

    const sortedCmds = Array.from(cmdCounts.entries())
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .map(([c]) => c)
    const sortedGenres = Array.from(genreSet).sort()

    let mn = Infinity
    let mx = -Infinity
    for (const c of cellMap.values()) {
      if (c.bestVal !== null) {
        if (c.bestVal < mn) mn = c.bestVal
        if (c.bestVal > mx) mx = c.bestVal
      }
    }

    return {
      commanders: sortedCmds,
      genres: sortedGenres,
      cells: cellMap,
      minVal: mn,
      maxVal: mx,
    }
  }, [runs, metric])

  const getCellStyle = (val) => {
    if (val === null || !Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
      return { backgroundColor: '#fafaf9', color: '#a8a29e' }
    }
    const span = maxVal - minVal
    let ratio = span > 1e-9 ? (val - minVal) / span : 0.75
    if (!metric.higherBetter) ratio = 1 - ratio
    ratio = Math.max(0, Math.min(1, ratio))

    // Smoothly interpolate from soft rose/amber (low) -> warm yellow (mid) -> emerald (high)
    const hue = Math.round(12 + ratio * 136) // 12 (red-orange) -> 148 (emerald)
    const sat = 72
    const light = 92 - ratio * 18 // 92% -> 74%
    return {
      backgroundColor: `hsl(${hue}, ${sat}%, ${light}%)`,
      color: ratio > 0.55 ? '#064e3b' : ratio > 0.25 ? '#78350f' : '#881337',
    }
  }

  if (!runs || runs.length === 0) return null

  return (
    <div className="bg-white border border-stone-200 rounded-xl shadow-xs overflow-hidden">
      <div className="px-4 py-2.5 bg-stone-50/70 border-b border-stone-200 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Flame className="w-4 h-4 text-amber-600" />
          <span className="text-xs font-semibold text-stone-800">指挥者 × 题材 表现热力图</span>
          <span className="text-[11px] text-stone-400 hidden sm:inline">点击格子可筛选并预览该组最优实验</span>
          {activeCell && (
            <button
              onClick={() => onSelectCell(null)}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] bg-amber-100 text-amber-900 border border-amber-300 hover:bg-amber-200"
            >
              已选: {activeCell.commander} × {activeCell.genre}
              <X className="w-3 h-3" />
            </button>
          )}
        </div>

        <div className="flex items-center gap-2">
          {!collapsed && (
            <div className="flex items-center bg-white border border-stone-200 rounded-lg p-0.5">
              {METRICS.map((m) => (
                <button
                  key={m.key}
                  onClick={() => setMetricKey(m.key)}
                  className={`px-2 py-0.5 rounded-md text-[11px] font-medium transition ${
                    metricKey === m.key
                      ? 'bg-stone-900 text-white'
                      : 'text-stone-600 hover:text-stone-900'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          )}
          <button
            onClick={() => setCollapsed((v) => !v)}
            className="px-2 py-1 rounded-lg text-[11px] text-stone-600 hover:bg-stone-200/60 flex items-center gap-1"
          >
            {collapsed ? (
              <>
                展开 <ChevronDown className="w-3.5 h-3.5" />
              </>
            ) : (
              <>
                收起 <ChevronUp className="w-3.5 h-3.5" />
              </>
            )}
          </button>
        </div>
      </div>

      {!collapsed && (
        <div className="p-3 overflow-x-auto">
          <table className="w-full border-collapse text-[11px]">
            <thead>
              <tr>
                <th className="text-left py-1.5 px-2 font-semibold text-stone-500 sticky left-0 bg-white z-10 min-w-[110px]">
                  指挥者 \ 题材
                </th>
                {genres.map((g) => (
                  <th key={g} className="py-1.5 px-2 font-semibold text-stone-600 text-center min-w-[92px]">
                    {g}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {commanders.map((cmd) => (
                <tr key={cmd} className="border-t border-stone-100">
                  <td className="py-1.5 px-2 font-medium text-stone-800 sticky left-0 bg-white z-10 whitespace-nowrap">
                    {cmd}
                  </td>
                  {genres.map((g) => {
                    const cell = cells.get(`${cmd}__${g}`)
                    const isSelected =
                      activeCell?.commander === cmd && activeCell?.genre === g
                    if (!cell) {
                      return (
                        <td key={g} className="p-1 text-center">
                          <div className="h-8 rounded-md bg-stone-50/70 text-stone-300 flex items-center justify-center">
                            —
                          </div>
                        </td>
                      )
                    }
                    const style = getCellStyle(cell.bestVal)
                    return (
                      <td key={g} className="p-1 text-center">
                        <button
                          type="button"
                          onClick={() =>
                            onSelectCell(
                              isSelected
                                ? null
                                : { commander: cmd, genre: g, bestRun: cell.bestRun }
                            )
                          }
                          style={style}
                          title={`${cmd} × ${g} (${cell.runs.length} 条实验)${
                            cell.bestRun ? ` | 最优: ${cell.bestRun.name}` : ''
                          }`}
                          className={`w-full h-8 rounded-md px-1.5 flex items-center justify-center gap-1 font-mono font-semibold transition cursor-pointer ${
                            isSelected
                              ? 'ring-2 ring-stone-900 ring-offset-1 shadow-xs'
                              : 'hover:brightness-95'
                          }`}
                        >
                          <span>
                            {cell.bestVal !== null ? metric.format(cell.bestVal) : '—'}
                          </span>
                          {cell.runs.length > 1 && (
                            <span className="text-[9px] opacity-70 font-sans">
                              ({cell.runs.length})
                            </span>
                          )}
                        </button>
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
