import React, { useMemo, useState } from 'react'
import { Search, Check, X, Sparkles, SlidersHorizontal, Trash2, Maximize2 } from 'lucide-react'
import { filesApi } from '../../api'
import { getRefImagePath } from './refImages'
import SplitZoomModal from './SplitZoomModal'

export default function CompareTab({
  runs,
  compareIds,
  onToggleCompare,
  onSetCompareIds,
}) {
  const [drawerOpen, setDrawerOpen] = useState(true)
  const [search, setSearch] = useState('')
  const [genreFilter, setGenreFilter] = useState('ALL')
  const [trackFilter, setTrackFilter] = useState('ALL')
  const [commanderFilter, setCommanderFilter] = useState('ALL')
  const [zoomRun, setZoomRun] = useState(null)

  const genres = useMemo(() => {
    const s = new Set(['ALL'])
    for (const r of runs || []) if (r.genre) s.add(r.genre)
    return Array.from(s)
  }, [runs])

  const commanders = useMemo(() => {
    const s = new Set(['ALL'])
    for (const r of runs || []) {
      if (genreFilter !== 'ALL' && r.genre !== genreFilter) continue
      if (trackFilter !== 'ALL' && r.track !== trackFilter) continue
      if (r.commander) s.add(r.commander)
    }
    return Array.from(s)
  }, [runs, genreFilter, trackFilter])

  const filteredSelectorRuns = useMemo(() => {
    const q = search.trim().toLowerCase()
    return (runs || [])
      .filter((r) => {
        if (genreFilter !== 'ALL' && r.genre !== genreFilter) return false
        if (trackFilter !== 'ALL' && r.track !== trackFilter) return false
        if (commanderFilter !== 'ALL' && r.commander !== commanderFilter) return false
        if (q) {
          const hay = `${r.name || ''} ${r.commander || ''} ${r.genre || ''} ${r.level || ''} ${r.notes || ''}`.toLowerCase()
          if (!hay.includes(q)) return false
        }
        return true
      })
      .sort((a, b) => (b.ssim ?? -1) - (a.ssim ?? -1))
  }, [runs, genreFilter, trackFilter, commanderFilter, search])

  const groupedByGenre = useMemo(() => {
    const groups = new Map()
    for (const r of filteredSelectorRuns) {
      const g = r.genre || 'Other'
      if (!groups.has(g)) groups.set(g, [])
      groups.get(g).push(r)
    }
    return Array.from(groups.entries())
  }, [filteredSelectorRuns])

  const compareRuns = useMemo(() => {
    const map = new Map((runs || []).map((r) => [r.id, r]))
    return compareIds.map((id) => map.get(id)).filter(Boolean)
  }, [runs, compareIds])

  // Check if all selected runs share one genre so we can pin a dedicated Reference column on the left
  const commonRefInfo = useMemo(() => {
    if (compareRuns.length === 0) return null
    const uniqueGenres = new Set(compareRuns.map((r) => r.genre))
    if (uniqueGenres.size !== 1) return null
    const refPath = getRefImagePath(compareRuns[0])
    if (!refPath) return null
    return { genre: compareRuns[0].genre, refPath }
  }, [compareRuns])

  const applyTop4Preset = () => {
    const top4 = filteredSelectorRuns.slice(0, 4).map((r) => r.id)
    onSetCompareIds(top4)
  }

  const applyGenreBestCommanders = () => {
    const targetGenre = genreFilter !== 'ALL' ? genreFilter : 'Portrait'
    const byCmd = new Map()
    for (const r of runs || []) {
      if (r.genre !== targetGenre) continue
      const prev = byCmd.get(r.commander)
      if (!prev || (r.ssim ?? -1) > (prev.ssim ?? -1)) {
        byCmd.set(r.commander, r)
      }
    }
    const picked = Array.from(byCmd.values())
      .sort((a, b) => (b.ssim ?? -1) - (a.ssim ?? -1))
      .slice(0, 6)
      .map((r) => r.id)
    onSetCompareIds(picked)
  }

  return (
    <div className="space-y-4">
      {/* Top selected chips & preset bar */}
      <div className="bg-white border border-stone-200 rounded-xl p-3 shadow-xs space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setDrawerOpen((v) => !v)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 border transition ${
                drawerOpen
                  ? 'bg-stone-900 text-white border-stone-900'
                  : 'bg-white text-stone-700 border-stone-200 hover:bg-stone-50'
              }`}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              {drawerOpen ? '收起选版面板' : '展开选版面板'}
            </button>
            <span className="text-xs text-stone-500">
              已选 <strong className="text-stone-900">{compareRuns.length}</strong> / 6 个版本
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={applyTop4Preset}
              className="px-2.5 py-1 rounded-lg text-xs bg-amber-50 text-amber-800 border border-amber-200 hover:bg-amber-100 flex items-center gap-1"
            >
              <Sparkles className="w-3 h-3" /> 当前筛选 Top 4
            </button>
            <button
              type="button"
              onClick={applyGenreBestCommanders}
              className="px-2.5 py-1 rounded-lg text-xs bg-stone-100 text-stone-700 hover:bg-stone-200"
            >
              {genreFilter !== 'ALL' ? genreFilter : 'Portrait'} 各模型最优
            </button>
            {compareRuns.length > 0 && (
              <button
                type="button"
                onClick={() => onSetCompareIds([])}
                className="px-2.5 py-1 rounded-lg text-xs text-rose-600 hover:bg-rose-50 flex items-center gap-1"
              >
                <Trash2 className="w-3 h-3" /> 清空
              </button>
            )}
          </div>
        </div>

        {compareRuns.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5 pt-1 border-t border-stone-100">
            {compareRuns.map((r) => (
              <span
                key={r.id}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs bg-amber-50 text-amber-900 border border-amber-200"
              >
                <span className="font-medium max-w-[180px] truncate">{r.name}</span>
                <span className="text-[10px] text-amber-700/80 font-mono">
                  {r.ssim != null ? `SSIM ${r.ssim}` : ''}
                </span>
                <button
                  type="button"
                  onClick={() => onToggleCompare(r.id)}
                  className="text-amber-700 hover:text-stone-900"
                  aria-label="移除"
                >
                  <X className="w-3 h-3" />
                </button>
              </span>
            ))}
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-4 items-start">
        {/* Left cascading selector drawer */}
        {drawerOpen && (
          <div className="lg:col-span-1 bg-white border border-stone-200 rounded-xl p-3 shadow-xs space-y-3">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-stone-400 absolute left-2.5 top-2.5" />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="搜索实验名、备注、模型..."
                className="w-full pl-8 pr-2.5 py-1.5 text-xs border border-stone-200 rounded-lg bg-stone-50/50 focus:bg-white focus:outline-none focus:border-amber-400"
              />
            </div>

            {/* Cascading step 1: Genre */}
            <div className="space-y-1">
              <div className="text-[11px] font-semibold text-stone-500">1. 题材</div>
              <div className="flex flex-wrap gap-1">
                {genres.map((g) => (
                  <button
                    key={g}
                    type="button"
                    onClick={() => {
                      setGenreFilter(g)
                      setCommanderFilter('ALL')
                    }}
                    className={`px-2 py-0.5 rounded-md text-[11px] transition ${
                      genreFilter === g
                        ? 'bg-stone-900 text-white font-medium'
                        : 'bg-stone-100 text-stone-600 hover:bg-stone-200'
                    }`}
                  >
                    {g === 'ALL' ? '全部' : g}
                  </button>
                ))}
              </div>
            </div>

            {/* Cascading step 2: Track & Commander */}
            <div className="grid grid-cols-2 gap-2">
              <div>
                <div className="text-[11px] font-semibold text-stone-500 mb-1">2. 轨道</div>
                <select
                  value={trackFilter}
                  onChange={(e) => {
                    setTrackFilter(e.target.value)
                    setCommanderFilter('ALL')
                  }}
                  className="w-full px-2 py-1 text-xs border border-stone-200 rounded-lg bg-white"
                >
                  <option value="ALL">全部轨道</option>
                  <option value="model">模型分级</option>
                  <option value="algorithm">算法原语</option>
                </select>
              </div>
              <div>
                <div className="text-[11px] font-semibold text-stone-500 mb-1">3. 指挥者</div>
                <select
                  value={commanderFilter}
                  onChange={(e) => setCommanderFilter(e.target.value)}
                  className="w-full px-2 py-1 text-xs border border-stone-200 rounded-lg bg-white"
                >
                  {commanders.map((c) => (
                    <option key={c} value={c}>
                      {c === 'ALL' ? '全部指挥者' : c}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {/* Grouped run checklist */}
            <div className="border-t border-stone-100 pt-2 max-h-[540px] overflow-y-auto space-y-3 pr-1">
              {groupedByGenre.length === 0 ? (
                <div className="text-xs text-stone-400 text-center py-6">无匹配实验</div>
              ) : (
                groupedByGenre.map(([g, items]) => (
                  <div key={g} className="space-y-1">
                    <div className="text-[11px] font-semibold text-stone-500 px-1 flex items-center justify-between">
                      <span>{g}</span>
                      <span className="font-mono text-[10px] text-stone-400">{items.length}</span>
                    </div>
                    {items.map((r) => {
                      const checked = compareIds.includes(r.id)
                      return (
                        <button
                          key={r.id}
                          type="button"
                          onClick={() => onToggleCompare(r.id)}
                          className={`w-full text-left px-2.5 py-2 rounded-lg border text-xs transition flex items-start gap-2 ${
                            checked
                              ? 'bg-amber-50 border-amber-300 text-stone-900'
                              : 'bg-white border-stone-100 hover:bg-stone-50 text-stone-700'
                          }`}
                        >
                          <span
                            className={`mt-0.5 w-4 h-4 rounded flex items-center justify-center shrink-0 border ${
                              checked
                                ? 'bg-amber-600 border-amber-600 text-white'
                                : 'border-stone-300 bg-white'
                            }`}
                          >
                            {checked && <Check className="w-3 h-3" />}
                          </span>
                          <div className="min-w-0 flex-1">
                            <div className="font-medium truncate" title={r.name}>
                              {r.name}
                            </div>
                            <div className="flex items-center justify-between text-[10px] text-stone-500 mt-0.5">
                              <span>
                                {r.commander} · {r.level}
                              </span>
                              <span className="font-mono">
                                {r.ssim != null ? `S:${r.ssim}` : ''}{' '}
                                {r.mae != null ? `M:${r.mae}` : ''}
                              </span>
                            </div>
                          </div>
                        </button>
                      )
                    })}
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {/* Right comparison cards */}
        <div className={drawerOpen ? 'lg:col-span-3' : 'lg:col-span-4'}>
          {compareRuns.length === 0 ? (
            <div className="bg-white border border-stone-200 rounded-xl p-12 text-center text-sm text-stone-400">
              请在左侧选版面板或榜单中勾选至少 2 个版本进行对比
            </div>
          ) : (
            <div className="overflow-x-auto pb-2">
              <div
                className="grid gap-3"
                style={{
                  gridTemplateColumns: `repeat(${
                    compareRuns.length + (commonRefInfo ? 1 : 0)
                  }, minmax(220px, 1fr))`,
                }}
              >
                {/* Pinned Original Reference column when all selected runs share the same genre */}
                {commonRefInfo && (
                  <div className="bg-stone-900 text-stone-100 border border-stone-800 rounded-xl p-3 shadow-xs flex flex-col gap-2.5">
                    <div>
                      <div className="text-xs font-bold text-amber-400">原图 Reference</div>
                      <div className="text-[11px] text-stone-400 mt-0.5">
                        {commonRefInfo.genre} · 基准参考原图
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => setZoomRun(compareRuns[0])}
                      className="block rounded-lg overflow-hidden border border-stone-700 bg-stone-950 relative group cursor-zoom-in"
                      title="点击分屏放大对比"
                    >
                      <img
                        src={filesApi.fileUrl(commonRefInfo.refPath, 'view')}
                        alt={`原图 ${commonRefInfo.genre}`}
                        className="w-full h-60 object-contain mx-auto"
                      />
                      <span className="absolute bottom-2 right-2 px-2 py-0.5 rounded bg-stone-900/80 text-[10px] text-stone-200 opacity-0 group-hover:opacity-100 transition flex items-center gap-1">
                        <Maximize2 className="w-3 h-3" /> 分屏放大
                      </span>
                    </button>
                    <div className="space-y-1 text-xs bg-stone-800/70 rounded-lg p-2.5 border border-stone-700/80 text-stone-300">
                      <div className="flex justify-between">
                        <span className="text-stone-400">目标 MAE</span>
                        <span className="font-mono font-bold text-white">0.00</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-stone-400">目标 SSIM</span>
                        <span className="font-mono font-bold text-emerald-400">1.000</span>
                      </div>
                      <div className="text-[11px] text-stone-400 pt-1">
                        点击任意版本成图可开启「左原图 / 右对比图」同步缩放对比
                      </div>
                    </div>
                  </div>
                )}

                {(() => {
                  const bestMae = Math.min(...compareRuns.map((x) => x.mae ?? 1e9))
                  const bestSsim = Math.max(...compareRuns.map((x) => x.ssim ?? -1))
                  const bestHf = Math.max(...compareRuns.map((x) => x.hf_corr ?? -1))
                  const bestGz = Math.min(...compareRuns.map((x) => x.gzip_kb ?? 1e9))
                  return compareRuns.map((r) => {
                    const refPath = !commonRefInfo ? getRefImagePath(r) : null
                    return (
                      <div
                        key={r.id}
                        className="bg-white border border-stone-200 rounded-xl p-3 shadow-xs flex flex-col gap-2.5"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div className="text-xs font-bold text-stone-900 line-clamp-1" title={r.name}>
                              {r.name}
                            </div>
                            <div className="text-[11px] text-stone-500 mt-0.5">
                              {r.commander} · {r.level} · {r.genre}
                            </div>
                          </div>
                          <button
                            type="button"
                            onClick={() => onToggleCompare(r.id)}
                            className="text-stone-400 hover:text-stone-700 shrink-0"
                            title="移出对比"
                          >
                            <X className="w-3.5 h-3.5" />
                          </button>
                        </div>

                        {/* If mixed genres, show mini ref + output side-by-side; otherwise full output with zoom */}
                        {refPath ? (
                          <div className="grid grid-cols-2 gap-1.5">
                            <button
                              type="button"
                              onClick={() => setZoomRun(r)}
                              className="relative rounded-lg overflow-hidden border border-stone-200 bg-stone-50 cursor-zoom-in group"
                              title="点击分屏放大对比"
                            >
                              <img
                                src={filesApi.fileUrl(refPath, 'view')}
                                alt={`原图 ${r.genre}`}
                                className="w-full h-44 object-contain mx-auto"
                              />
                              <span className="absolute top-1 left-1 px-1.5 py-0.5 rounded bg-stone-900/75 text-[10px] text-white">
                                原图
                              </span>
                            </button>
                            <button
                              type="button"
                              onClick={() => setZoomRun(r)}
                              className="relative rounded-lg overflow-hidden border border-stone-200 bg-stone-50 cursor-zoom-in group"
                              title="点击分屏放大对比"
                            >
                              {r.image_path ? (
                                <img
                                  src={filesApi.fileUrl(r.image_path, 'view')}
                                  alt={r.name}
                                  className="w-full h-44 object-contain mx-auto"
                                />
                              ) : (
                                <div className="h-44 flex items-center justify-center text-[11px] text-stone-400">
                                  暂无成图
                                </div>
                              )}
                              <span className="absolute top-1 left-1 px-1.5 py-0.5 rounded bg-amber-600/85 text-[10px] text-white">
                                成图
                              </span>
                            </button>
                          </div>
                        ) : r.image_path ? (
                          <button
                            type="button"
                            onClick={() => setZoomRun(r)}
                            className="block rounded-lg overflow-hidden border border-stone-200 bg-stone-50 relative group cursor-zoom-in"
                            title="点击分屏放大对比"
                          >
                            <img
                              src={filesApi.fileUrl(r.image_path, 'view')}
                              alt={r.name}
                              className="w-full h-60 object-contain mx-auto"
                            />
                            <span className="absolute bottom-2 right-2 px-2 py-0.5 rounded bg-stone-900/80 text-[10px] text-white opacity-0 group-hover:opacity-100 transition flex items-center gap-1">
                              <Maximize2 className="w-3 h-3" /> 放大对比
                            </span>
                          </button>
                        ) : (
                          <div className="h-60 rounded-lg border border-dashed border-stone-200 flex items-center justify-center text-xs text-stone-400">
                            暂无成图
                          </div>
                        )}

                        <button
                          type="button"
                          onClick={() => setZoomRun(r)}
                          className="w-full py-1 rounded-lg bg-stone-100 hover:bg-amber-50 hover:text-amber-900 text-stone-700 text-[11px] font-medium flex items-center justify-center gap-1 transition"
                        >
                          <Maximize2 className="w-3 h-3" /> 左原图 / 右成图 同步放大
                        </button>

                        <div className="space-y-1 text-xs bg-stone-50 rounded-lg p-2.5 border border-stone-100">
                          <div className="flex justify-between">
                            <span className="text-stone-500">全图 MAE ↓</span>
                            <span
                              className={`font-mono font-bold ${
                                r.mae === bestMae ? 'text-emerald-700' : 'text-stone-800'
                              }`}
                            >
                              {r.mae ?? '—'}
                            </span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-stone-500">SSIM ↑</span>
                            <span
                              className={`font-mono font-bold ${
                                r.ssim === bestSsim ? 'text-emerald-700' : 'text-stone-800'
                              }`}
                            >
                              {r.ssim ?? '—'}
                            </span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-stone-500">高频 HF ↑</span>
                            <span
                              className={`font-mono font-bold ${
                                r.hf_corr === bestHf && bestHf > -1 ? 'text-sky-700' : 'text-stone-700'
                              }`}
                            >
                              {r.hf_corr != null ? r.hf_corr.toFixed(3) : '—'}
                            </span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-stone-500">眼镜 / 胡须 MAE</span>
                            <span className="font-mono text-stone-700">
                              {r.glasses_mae ?? '—'} / {r.beard_mae ?? '—'}
                            </span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-stone-500">Gzip 体积</span>
                            <span
                              className={`font-mono ${
                                r.gzip_kb === bestGz ? 'text-emerald-700 font-bold' : 'text-stone-700'
                              }`}
                            >
                              {r.gzip_kb != null ? `${r.gzip_kb} KB` : '—'}
                            </span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-stone-500">图元 / 耗时</span>
                            <span className="font-mono text-stone-600">
                              {r.primitives || '—'} / {r.time_s != null ? `${r.time_s}s` : '—'}
                            </span>
                          </div>
                        </div>
                        {r.notes && (
                          <div className="text-[11px] text-stone-500 leading-relaxed">{r.notes}</div>
                        )}
                      </div>
                    )
                  })
                })()}
              </div>
            </div>
          )}
        </div>
      </div>

      {zoomRun && (
        <SplitZoomModal
          run={zoomRun}
          runsList={compareRuns}
          onSelectRun={setZoomRun}
          onClose={() => setZoomRun(null)}
        />
      )}
    </div>
  )
}
