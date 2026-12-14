import React, { useEffect, useMemo, useState } from 'react'
import {
  Trophy, FileText, Plus, RefreshCw, ArrowUpDown, Image as ImageIcon,
  Check, Columns, Search, X, Sparkles, ArrowRight, RotateCcw, Maximize2
} from 'lucide-react'
import { benchmarkApi, filesApi } from '../api'
import HeatmapMatrix from './leaderboard/HeatmapMatrix'
import CompareTab from './leaderboard/CompareTab'
import LogTimelineTab from './leaderboard/LogTimelineTab'
import SplitZoomModal from './leaderboard/SplitZoomModal'
import { getRefImagePath } from './leaderboard/refImages'

export default function LeaderboardView({ onError }) {
  const [subTab, setSubTab] = useState('leaderboard')
  const [data, setData] = useState({ runs: [], log_markdown: '' })
  const [loading, setLoading] = useState(true)

  // Filters & sorting
  const [search, setSearch] = useState('')
  const [genreFilter, setGenreFilter] = useState('ALL')
  const [trackFilter, setTrackFilter] = useState('ALL')
  const [commanderFilter, setCommanderFilter] = useState('ALL')
  const [levelFilter, setLevelFilter] = useState('ALL')
  const [activeCell, setActiveCell] = useState(null)
  const [sortBy, setSortBy] = useState('ssim')
  const [sortDesc, setSortDesc] = useState(true)

  const [selectedRun, setSelectedRun] = useState(null)
  const [zoomRun, setZoomRun] = useState(null)
  const [compareIds, setCompareIds] = useState([])
  const [compareInitialized, setCompareInitialized] = useState(false)

  // Add Run form state
  const [showAddRun, setShowAddRun] = useState(false)
  const [runForm, setRunForm] = useState({
    name: '',
    track: 'model',
    commander: '4B',
    level: 'L1',
    genre: 'Portrait',
    primitives: 5000,
    mae: '',
    ssim: '',
    gzip_kb: '',
    time_s: '',
    token_cost: '',
    notes: '',
  })

  // Iteration log form state
  const [logForm, setLogForm] = useState({
    stage: 'M3.8.2',
    title: '',
    metrics: '',
    summary: '',
    next_step: '',
  })
  const [savingMsg, setSavingMsg] = useState('')

  const load = async (silent = false) => {
    if (!silent) setLoading(true)
    try {
      const res = await benchmarkApi.get()
      setData(res)
      if (!selectedRun && res.runs?.length) {
        const sorted = [...res.runs].sort((a, b) => (b.ssim ?? -1) - (a.ssim ?? -1))
        setSelectedRun(sorted[0])
      }
      if (!compareInitialized && res.runs?.length) {
        const top4 = [...res.runs]
          .sort((a, b) => (b.ssim ?? -1) - (a.ssim ?? -1))
          .slice(0, 4)
          .map((r) => r.id)
        setCompareIds(top4)
        setCompareInitialized(true)
      }
    } catch (e) {
      if (!silent) onError?.(e.message)
    } finally {
      if (!silent) setLoading(false)
    }
  }

  useEffect(() => {
    load(false)
    const timer = setInterval(() => load(true), 5000)
    return () => clearInterval(timer)
  }, [])

  const genres = useMemo(() => {
    const s = new Set(['ALL'])
    for (const r of data.runs || []) if (r.genre) s.add(r.genre)
    return Array.from(s)
  }, [data.runs])

  const commanders = useMemo(() => {
    const s = new Set(['ALL'])
    for (const r of data.runs || []) if (r.commander) s.add(r.commander)
    return Array.from(s).sort((a, b) => (a === 'ALL' ? -1 : b === 'ALL' ? 1 : a.localeCompare(b)))
  }, [data.runs])

  const levels = useMemo(() => {
    const s = new Set(['ALL'])
    for (const r of data.runs || []) if (r.level) s.add(r.level)
    return Array.from(s)
  }, [data.runs])

  const filteredRuns = useMemo(() => {
    const q = search.trim().toLowerCase()
    const list = (data.runs || []).filter((r) => {
      if (genreFilter !== 'ALL' && r.genre !== genreFilter) return false
      if (trackFilter !== 'ALL' && r.track !== trackFilter) return false
      if (commanderFilter !== 'ALL' && r.commander !== commanderFilter) return false
      if (levelFilter !== 'ALL' && r.level !== levelFilter) return false
      if (activeCell) {
        if ((r.commander || 'Unknown') !== activeCell.commander) return false
        if ((r.genre || 'Unknown') !== activeCell.genre) return false
      }
      if (q) {
        const hay = `${r.name || ''} ${r.commander || ''} ${r.genre || ''} ${r.level || ''} ${r.notes || ''}`.toLowerCase()
        if (!hay.includes(q)) return false
      }
      return true
    })
    return [...list].sort((a, b) => {
      const va = a[sortBy] ?? (sortDesc ? -1e9 : 1e9)
      const vb = b[sortBy] ?? (sortDesc ? -1e9 : 1e9)
      return sortDesc ? vb - va : va - vb
    })
  }, [data.runs, search, genreFilter, trackFilter, commanderFilter, levelFilter, activeCell, sortBy, sortDesc])

  const hasActiveFilters =
    search.trim() !== '' ||
    genreFilter !== 'ALL' ||
    trackFilter !== 'ALL' ||
    commanderFilter !== 'ALL' ||
    levelFilter !== 'ALL' ||
    activeCell !== null

  const resetFilters = () => {
    setSearch('')
    setGenreFilter('ALL')
    setTrackFilter('ALL')
    setCommanderFilter('ALL')
    setLevelFilter('ALL')
    setActiveCell(null)
  }

  const handleSelectHeatmapCell = (cell) => {
    setActiveCell(cell)
    if (cell?.bestRun) {
      setSelectedRun(cell.bestRun)
    }
  }

  const handleSort = (col, defaultDesc = false) => {
    if (sortBy === col) {
      setSortDesc(!sortDesc)
    } else {
      setSortBy(col)
      setSortDesc(defaultDesc)
    }
  }

  const toggleCompare = (id, e) => {
    e?.stopPropagation()
    setCompareIds((prev) =>
      prev.includes(id)
        ? prev.filter((x) => x !== id)
        : prev.length >= 6
          ? [...prev.slice(1), id]
          : [...prev, id]
    )
  }

  const pickTop4Filtered = () => {
    setCompareIds(filteredRuns.slice(0, 4).map((r) => r.id))
  }

  const compareRuns = useMemo(() => {
    const map = new Map((data.runs || []).map((r) => [r.id, r]))
    return compareIds.map((id) => map.get(id)).filter(Boolean)
  }, [data.runs, compareIds])

  const submitRun = async (e) => {
    e.preventDefault()
    try {
      await benchmarkApi.upsertEntry({
        ...runForm,
        primitives: Number(runForm.primitives) || 0,
        mae: runForm.mae === '' ? null : Number(runForm.mae),
        ssim: runForm.ssim === '' ? null : Number(runForm.ssim),
        gzip_kb: runForm.gzip_kb === '' ? null : Number(runForm.gzip_kb),
        time_s: runForm.time_s === '' ? null : Number(runForm.time_s),
        token_cost: runForm.token_cost === '' ? null : Number(runForm.token_cost),
      })
      setShowAddRun(false)
      setRunForm({
        name: '', track: 'model', commander: '4B', level: 'L1', genre: 'Portrait',
        primitives: 5000, mae: '', ssim: '', gzip_kb: '', time_s: '', token_cost: '', notes: '',
      })
      await load()
      setSavingMsg('已录入新榜单记录')
      setTimeout(() => setSavingMsg(''), 2500)
    } catch (err) {
      onError?.(err.message)
    }
  }

  const submitLogAppend = async (e) => {
    e.preventDefault()
    try {
      const res = await benchmarkApi.appendLog(logForm)
      setData((prev) => ({ ...prev, log_markdown: res.content }))
      setLogForm({ stage: 'M3.8.2', title: '', metrics: '', summary: '', next_step: '' })
      setSavingMsg('已追加写入 ITERATION_LOG.md')
      setTimeout(() => setSavingMsg(''), 2500)
    } catch (err) {
      onError?.(err.message)
    }
  }

  const saveRawMarkdown = async (content) => {
    try {
      await benchmarkApi.saveLog(content)
      setData((prev) => ({ ...prev, log_markdown: content }))
      setSavingMsg('已保存 ITERATION_LOG.md')
      setTimeout(() => setSavingMsg(''), 2500)
    } catch (err) {
      onError?.(err.message)
    }
  }

  return (
    <div className="space-y-4">
      {/* Sub-navigation tabs */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => setSubTab('leaderboard')}
            className={`px-3.5 py-2 rounded-lg text-sm font-medium flex items-center gap-2 transition ${
              subTab === 'leaderboard'
                ? 'bg-amber-600 text-white shadow-xs'
                : 'bg-white border border-stone-200 text-stone-700 hover:bg-stone-50'
            }`}
          >
            <Trophy className="w-4 h-4" />
            模型与算法榜单 ({data.runs?.length || 0})
          </button>
          <button
            onClick={() => setSubTab('compare')}
            className={`px-3.5 py-2 rounded-lg text-sm font-medium flex items-center gap-2 transition ${
              subTab === 'compare'
                ? 'bg-amber-600 text-white shadow-xs'
                : 'bg-white border border-stone-200 text-stone-700 hover:bg-stone-50'
            }`}
          >
            <Columns className="w-4 h-4" />
            多版本对比 ({compareRuns.length})
          </button>
          <button
            onClick={() => setSubTab('log')}
            className={`px-3.5 py-2 rounded-lg text-sm font-medium flex items-center gap-2 transition ${
              subTab === 'log'
                ? 'bg-amber-600 text-white shadow-xs'
                : 'bg-white border border-stone-200 text-stone-700 hover:bg-stone-50'
            }`}
          >
            <FileText className="w-4 h-4" />
            迭代日志 (ITERATION_LOG.md)
          </button>
          {savingMsg && (
            <span className="text-xs px-2.5 py-1 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 flex items-center gap-1">
              <Check className="w-3.5 h-3.5" /> {savingMsg}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {subTab === 'leaderboard' && (
            <button
              onClick={() => setShowAddRun((v) => !v)}
              className="px-3 py-1.5 rounded-lg text-xs font-medium bg-stone-900 text-white hover:bg-stone-800 flex items-center gap-1.5"
            >
              <Plus className="w-3.5 h-3.5" /> 录入跑分
            </button>
          )}
          <button
            onClick={() => load(false)}
            disabled={loading}
            className="px-2.5 py-1.5 rounded-lg text-xs bg-white border border-stone-200 text-stone-600 hover:bg-stone-50 flex items-center gap-1"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} /> 刷新
          </button>
        </div>
      </div>

      {subTab === 'leaderboard' && (
        <div className="space-y-4">
          {showAddRun && (
            <form onSubmit={submitRun} className="bg-white border border-stone-200 rounded-xl p-4 grid grid-cols-2 md:grid-cols-4 gap-3 shadow-xs">
              <input
                required
                placeholder="实验名称（如 Flash L3 街景返修）"
                value={runForm.name}
                onChange={(e) => setRunForm({ ...runForm, name: e.target.value })}
                className="col-span-2 px-3 py-1.5 text-sm border border-stone-200 rounded-lg"
              />
              <select
                value={runForm.commander}
                onChange={(e) => setRunForm({ ...runForm, commander: e.target.value })}
                className="px-3 py-1.5 text-sm border border-stone-200 rounded-lg bg-white"
              >
                <option value="A0_Engine">A0 (固定脚本)</option>
                <option value="A1_Adaptive">A1 (自适应引擎)</option>
                <option value="4B">4B 小模型</option>
                <option value="9B">9B 小模型</option>
                <option value="Flash">Flash 模型</option>
                <option value="Strong_LLM">强推理大模型</option>
                <option value="GPT-5.3-Codex">GPT-5.3-Codex</option>
              </select>
              <select
                value={runForm.level}
                onChange={(e) => setRunForm({ ...runForm, level: e.target.value })}
                className="px-3 py-1.5 text-sm border border-stone-200 rounded-lg bg-white"
              >
                <option value="L1">Level 1 (工具操作)</option>
                <option value="L2">Level 2 (自主规划)</option>
                <option value="L3">Level 3 (审稿返修)</option>
                <option value="L4">Level 4 (风格创作)</option>
              </select>
              <input
                placeholder="题材 (Portrait / Street / Forest)"
                value={runForm.genre}
                onChange={(e) => setRunForm({ ...runForm, genre: e.target.value })}
                className="px-3 py-1.5 text-sm border border-stone-200 rounded-lg"
              />
              <input
                type="number"
                step="0.001"
                placeholder="MAE"
                value={runForm.mae}
                onChange={(e) => setRunForm({ ...runForm, mae: e.target.value })}
                className="px-3 py-1.5 text-sm border border-stone-200 rounded-lg"
              />
              <input
                type="number"
                step="0.0001"
                placeholder="SSIM"
                value={runForm.ssim}
                onChange={(e) => setRunForm({ ...runForm, ssim: e.target.value })}
                className="px-3 py-1.5 text-sm border border-stone-200 rounded-lg"
              />
              <input
                type="number"
                step="0.1"
                placeholder="Gzip (KB)"
                value={runForm.gzip_kb}
                onChange={(e) => setRunForm({ ...runForm, gzip_kb: e.target.value })}
                className="px-3 py-1.5 text-sm border border-stone-200 rounded-lg"
              />
              <input
                placeholder="备注说明"
                value={runForm.notes}
                onChange={(e) => setRunForm({ ...runForm, notes: e.target.value })}
                className="col-span-2 md:col-span-3 px-3 py-1.5 text-sm border border-stone-200 rounded-lg"
              />
              <button type="submit" className="px-4 py-1.5 rounded-lg bg-amber-600 text-white text-sm font-medium hover:bg-amber-700">
                保存条目
              </button>
            </form>
          )}

          {/* Heatmap matrix */}
          <HeatmapMatrix
            runs={data.runs || []}
            activeCell={activeCell}
            onSelectCell={handleSelectHeatmapCell}
          />

          {/* Compact filter bar */}
          <div className="bg-white border border-stone-200 rounded-xl p-3 shadow-xs space-y-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <div className="relative flex-1 min-w-[200px]">
                <Search className="w-3.5 h-3.5 text-stone-400 absolute left-2.5 top-2.5" />
                <input
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder="搜索实验名、指挥者、备注..."
                  className="w-full pl-8 pr-3 py-1.5 text-xs border border-stone-200 rounded-lg bg-stone-50/50 focus:bg-white focus:outline-none focus:border-amber-400"
                />
              </div>

              <select
                value={genreFilter}
                onChange={(e) => setGenreFilter(e.target.value)}
                className="px-2.5 py-1.5 text-xs border border-stone-200 rounded-lg bg-white text-stone-700"
              >
                {genres.map((g) => (
                  <option key={g} value={g}>
                    {g === 'ALL' ? '全部题材' : `题材: ${g}`}
                  </option>
                ))}
              </select>

              <select
                value={commanderFilter}
                onChange={(e) => setCommanderFilter(e.target.value)}
                className="px-2.5 py-1.5 text-xs border border-stone-200 rounded-lg bg-white text-stone-700"
              >
                {commanders.map((c) => (
                  <option key={c} value={c}>
                    {c === 'ALL' ? '全部指挥者' : `指挥者: ${c}`}
                  </option>
                ))}
              </select>

              <select
                value={levelFilter}
                onChange={(e) => setLevelFilter(e.target.value)}
                className="px-2.5 py-1.5 text-xs border border-stone-200 rounded-lg bg-white text-stone-700"
              >
                {levels.map((l) => (
                  <option key={l} value={l}>
                    {l === 'ALL' ? '全部层级' : `层级: ${l}`}
                  </option>
                ))}
              </select>

              <div className="flex items-center gap-1">
                {[
                  ['ALL', '全部轨道'],
                  ['model', '模型分级'],
                  ['algorithm', '算法原语'],
                ].map(([val, label]) => (
                  <button
                    key={val}
                    onClick={() => setTrackFilter(val)}
                    className={`px-2.5 py-1.5 rounded-lg text-xs font-medium transition ${
                      trackFilter === val
                        ? 'bg-amber-100 text-amber-900 border border-amber-300'
                        : 'bg-stone-50 border border-stone-200 text-stone-600 hover:bg-stone-100'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {hasActiveFilters && (
                <button
                  onClick={resetFilters}
                  className="px-2.5 py-1.5 rounded-lg text-xs text-stone-600 hover:bg-stone-100 border border-stone-200 flex items-center gap-1"
                >
                  <RotateCcw className="w-3 h-3" /> 重置
                </button>
              )}
            </div>

            {/* Compare selection bar */}
            <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-stone-100">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-[11px] text-stone-500">
                  筛选结果 <strong className="text-stone-800">{filteredRuns.length}</strong> 条 ·
                  已选对比 <strong className="text-amber-700">{compareRuns.length}</strong>/6：
                </span>
                {compareRuns.map((r) => (
                  <span
                    key={r.id}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] bg-amber-50 text-amber-900 border border-amber-200"
                  >
                    <span className="max-w-[120px] truncate">{r.name}</span>
                    <button
                      type="button"
                      onClick={(e) => toggleCompare(r.id, e)}
                      className="text-amber-700 hover:text-stone-900"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </span>
                ))}
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={pickTop4Filtered}
                  className="px-2.5 py-1 rounded-lg text-[11px] font-medium bg-stone-100 text-stone-700 hover:bg-stone-200 flex items-center gap-1"
                >
                  <Sparkles className="w-3 h-3 text-amber-600" /> 一键选当前 Top 4
                </button>
                {compareRuns.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setCompareIds([])}
                    className="px-2 py-1 rounded-lg text-[11px] text-stone-500 hover:bg-stone-100"
                  >
                    清空
                  </button>
                )}
                <button
                  type="button"
                  disabled={compareRuns.length < 2}
                  onClick={() => setSubTab('compare')}
                  className="px-2.5 py-1 rounded-lg text-[11px] font-medium bg-amber-600 text-white hover:bg-amber-700 disabled:opacity-40 flex items-center gap-1"
                >
                  去对比 <ArrowRight className="w-3 h-3" />
                </button>
              </div>
            </div>
          </div>

          {/* Table + Preview */}
          <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
            <div className="xl:col-span-2 bg-white border border-stone-200 rounded-xl overflow-hidden shadow-xs">
              <div className="overflow-x-auto max-h-[680px] overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-stone-50 border-b border-stone-200 text-stone-600 sticky top-0 z-10">
                    <tr>
                      <th className="py-2.5 px-2 w-8 text-center">对比</th>
                      <th className="py-2.5 px-3 font-semibold">实验 / 模型</th>
                      <th className="py-2.5 px-2 font-semibold">指挥者</th>
                      <th className="py-2.5 px-2 font-semibold">题材</th>
                      <th className="py-2.5 px-2 font-semibold cursor-pointer hover:text-stone-900" onClick={() => handleSort('mae', false)}>
                        <span className="inline-flex items-center gap-1">MAE ↓ <ArrowUpDown className="w-3 h-3" /></span>
                      </th>
                      <th className="py-2.5 px-2 font-semibold cursor-pointer hover:text-stone-900" onClick={() => handleSort('ssim', true)}>
                        <span className="inline-flex items-center gap-1">SSIM ↑ <ArrowUpDown className="w-3 h-3" /></span>
                      </th>
                      <th className="py-2.5 px-2 font-semibold cursor-pointer hover:text-stone-900" onClick={() => handleSort('hf_corr', true)}>
                        <span className="inline-flex items-center gap-1">HF ↑ <ArrowUpDown className="w-3 h-3" /></span>
                      </th>
                      <th className="py-2.5 px-2 font-semibold cursor-pointer hover:text-stone-900" onClick={() => handleSort('gzip_kb', false)}>
                        <span className="inline-flex items-center gap-1">Gzip KB <ArrowUpDown className="w-3 h-3" /></span>
                      </th>
                      <th className="py-2.5 px-2 font-semibold cursor-pointer hover:text-stone-900" onClick={() => handleSort('time_s', false)}>
                        耗时
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-stone-100">
                    {filteredRuns.length === 0 ? (
                      <tr>
                        <td colSpan={9} className="py-10 text-center text-stone-400">
                          无符合条件的实验记录
                        </td>
                      </tr>
                    ) : (
                      filteredRuns.map((r) => {
                        const active = selectedRun?.id === r.id
                        const compared = compareIds.includes(r.id)
                        return (
                          <tr
                            key={r.id}
                            onClick={() => setSelectedRun(r)}
                            className={`cursor-pointer transition ${active ? 'bg-amber-50/90' : 'hover:bg-stone-50'}`}
                          >
                            <td className="py-2.5 px-2 text-center" onClick={(e) => toggleCompare(r.id, e)}>
                              <input
                                type="checkbox"
                                checked={compared}
                                onChange={() => {}}
                                className="rounded border-stone-300 text-amber-600 cursor-pointer"
                              />
                            </td>
                            <td className="py-2.5 px-3 font-medium text-stone-900">
                              <div>{r.name}</div>
                              <div className="text-[11px] text-stone-400">{r.primitives ? `${r.primitives} 图元` : ''}</div>
                            </td>
                            <td className="py-2.5 px-2">
                              <span className="px-1.5 py-0.5 rounded bg-stone-100 text-stone-700 font-medium">{r.commander}</span>
                              <span className="ml-1 text-[10px] text-stone-400">{r.level}</span>
                            </td>
                            <td className="py-2.5 px-2 text-stone-600">{r.genre}</td>
                            <td className="py-2.5 px-2 font-mono font-semibold text-stone-800">{r.mae ?? '—'}</td>
                            <td className="py-2.5 px-2 font-mono font-semibold text-emerald-700">{r.ssim ?? '—'}</td>
                            <td className="py-2.5 px-2 font-mono text-sky-700">{r.hf_corr != null ? r.hf_corr.toFixed(3) : '—'}</td>
                            <td
                              className="py-2.5 px-2 font-mono text-stone-600"
                              title={r.independent_bytes ? `独立总字节: ${r.independent_bytes} B` : ''}
                            >
                              {r.gzip_kb != null ? `${r.gzip_kb}` : '—'}
                              {r.dict_dep_kb > 0 && <span className="text-[10px] text-amber-600 ml-1">+{r.dict_dep_kb}</span>}
                            </td>
                            <td className="py-2.5 px-2 font-mono text-stone-500">{r.time_s != null ? `${r.time_s}s` : '—'}</td>
                          </tr>
                        )
                      })
                    )}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="bg-white border border-stone-200 rounded-xl p-4 shadow-xs space-y-3 h-fit xl:sticky xl:top-4">
              {selectedRun ? (
                <>
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="text-sm font-semibold text-stone-900">{selectedRun.name}</div>
                      <div className="text-xs text-stone-500 mt-0.5">
                        {selectedRun.commander} · {selectedRun.level} · {selectedRun.genre}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={(e) => toggleCompare(selectedRun.id, e)}
                      className={`px-2 py-1 rounded-lg text-[11px] font-medium border shrink-0 ${
                        compareIds.includes(selectedRun.id)
                          ? 'bg-amber-50 text-amber-900 border-amber-300'
                          : 'bg-stone-50 text-stone-600 border-stone-200 hover:bg-stone-100'
                      }`}
                    >
                      {compareIds.includes(selectedRun.id) ? '已加入对比' : '+ 加入对比'}
                    </button>
                  </div>
                  {(() => {
                    const refPath = getRefImagePath(selectedRun)
                    return (
                      <div className="space-y-2">
                        <div className="grid grid-cols-2 gap-2">
                          <button
                            type="button"
                            onClick={() => setZoomRun(selectedRun)}
                            className="relative rounded-lg overflow-hidden border border-stone-200 bg-stone-50 cursor-zoom-in group text-left"
                            title="点击分屏放大对比"
                          >
                            {refPath ? (
                              <img
                                src={filesApi.fileUrl(refPath, 'view')}
                                alt={`原图 ${selectedRun.genre}`}
                                className="w-full h-48 object-contain mx-auto"
                              />
                            ) : (
                              <div className="h-48 flex items-center justify-center text-stone-400 text-xs">
                                暂无原图
                              </div>
                            )}
                            <span className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded bg-stone-900/80 text-[10px] font-medium text-white">
                              原图
                            </span>
                          </button>

                          <button
                            type="button"
                            onClick={() => setZoomRun(selectedRun)}
                            className="relative rounded-lg overflow-hidden border border-stone-200 bg-stone-50 cursor-zoom-in group text-left"
                            title="点击分屏放大对比"
                          >
                            {selectedRun.image_path ? (
                              <img
                                src={filesApi.fileUrl(selectedRun.image_path, 'view')}
                                alt={selectedRun.name}
                                className="w-full h-48 object-contain mx-auto"
                              />
                            ) : (
                              <div className="h-48 flex items-center justify-center text-stone-400 text-xs gap-1">
                                <ImageIcon className="w-4 h-4" /> 暂无成图
                              </div>
                            )}
                            <span className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded bg-amber-600/90 text-[10px] font-medium text-white">
                              成图
                            </span>
                          </button>
                        </div>
                        <button
                          type="button"
                          onClick={() => setZoomRun(selectedRun)}
                          className="w-full py-1.5 rounded-lg bg-stone-900 hover:bg-stone-800 text-white text-xs font-medium flex items-center justify-center gap-1.5 transition"
                        >
                          <Maximize2 className="w-3.5 h-3.5" /> 左原图 / 右成图 同步放大对比
                        </button>
                      </div>
                    )
                  })()}
                  <div className="grid grid-cols-3 gap-2 text-center bg-stone-50 p-2.5 rounded-lg border border-stone-100">
                    <div>
                      <div className="text-[11px] text-stone-400">MAE</div>
                      <div className="text-sm font-mono font-bold text-stone-800">{selectedRun.mae ?? '—'}</div>
                    </div>
                    <div>
                      <div className="text-[11px] text-stone-400">SSIM</div>
                      <div className="text-sm font-mono font-bold text-emerald-700">{selectedRun.ssim ?? '—'}</div>
                    </div>
                    <div>
                      <div className="text-[11px] text-stone-400">Gzip</div>
                      <div className="text-sm font-mono font-bold text-stone-700">{selectedRun.gzip_kb != null ? `${selectedRun.gzip_kb}KB` : '—'}</div>
                    </div>
                  </div>
                  {selectedRun.notes && (
                    <p className="text-xs text-stone-600 bg-amber-50/60 border border-amber-100 rounded-lg p-2.5">
                      {selectedRun.notes}
                    </p>
                  )}
                  {selectedRun.compare_path && selectedRun.compare_path !== selectedRun.image_path && (
                    <a
                      href={filesApi.fileUrl(selectedRun.compare_path, 'view')}
                      target="_blank"
                      rel="noreferrer"
                      className="block text-center text-xs text-amber-700 hover:underline"
                    >
                      查看多组并排对比图 ↗
                    </a>
                  )}
                </>
              ) : (
                <div className="text-xs text-stone-400 py-10 text-center">点击左侧榜单查看效果图与详情</div>
              )}
            </div>
          </div>
        </div>
      )}

      {subTab === 'compare' && (
        <CompareTab
          runs={data.runs || []}
          compareIds={compareIds}
          onToggleCompare={toggleCompare}
          onSetCompareIds={setCompareIds}
        />
      )}

      {subTab === 'log' && (
        <LogTimelineTab
          logMarkdown={data.log_markdown || ''}
          logForm={logForm}
          setLogForm={setLogForm}
          onSubmitLogAppend={submitLogAppend}
          onSaveRawMarkdown={saveRawMarkdown}
        />
      )}

      {zoomRun && (
        <SplitZoomModal
          run={zoomRun}
          runsList={filteredRuns}
          onSelectRun={(r) => {
            setZoomRun(r)
            setSelectedRun(r)
          }}
          onClose={() => setZoomRun(null)}
        />
      )}
    </div>
  )
}
