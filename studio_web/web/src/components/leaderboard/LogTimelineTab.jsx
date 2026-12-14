import React, { useMemo, useState } from 'react'
import { Search, Edit3, Plus, ChevronDown, ChevronRight, Clock, Tag, BookOpen } from 'lucide-react'
import ReportMarkdown from '../ReportMarkdown'

function parseLogSections(markdown) {
  if (!markdown) return { docTitle: '', sections: [] }
  const lines = markdown.split('\n')
  let docTitle = ''
  const sections = []
  let current = null

  for (const line of lines) {
    if (line.startsWith('# ') && !docTitle && !current) {
      docTitle = line.slice(2).trim()
      continue
    }
    if (line.startsWith('## ')) {
      if (current) sections.push(current)
      let heading = line.slice(3).trim()
      let stage = '概览'
      let date = ''

      const stageMatch = heading.match(/^\[([^\]]+)\]\s*(.*)$/)
      if (stageMatch) {
        stage = stageMatch[1].trim()
        heading = stageMatch[2].trim()
      }

      const dateMatch = heading.match(/[（(](\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2})?)[）)]\s*$/)
      if (dateMatch) {
        date = dateMatch[1]
        heading = heading.slice(0, dateMatch.index).trim()
      }

      current = {
        id: `sec_${sections.length}`,
        stage,
        title: heading,
        date,
        bodyLines: [],
      }
    } else if (current) {
      current.bodyLines.push(line)
    }
  }
  if (current) sections.push(current)

  return {
    docTitle,
    sections: sections.map((s) => ({
      ...s,
      body: s.bodyLines.join('\n').trim(),
    })),
  }
}

export default function LogTimelineTab({
  logMarkdown,
  logForm,
  setLogForm,
  onSubmitLogAppend,
  onSaveRawMarkdown,
}) {
  const [search, setSearch] = useState('')
  const [stageFilter, setStageFilter] = useState('ALL')
  const [activeId, setActiveId] = useState(null)
  const [collapsedIds, setCollapsedIds] = useState(() => new Set())
  const [showAppend, setShowAppend] = useState(false)
  const [editingRaw, setEditingRaw] = useState(false)
  const [rawLog, setRawLog] = useState(logMarkdown || '')

  const { docTitle, sections } = useMemo(() => parseLogSections(logMarkdown), [logMarkdown])

  const stages = useMemo(() => {
    const s = new Set(['ALL'])
    for (const sec of sections) s.add(sec.stage)
    return Array.from(s)
  }, [sections])

  const filteredSections = useMemo(() => {
    const q = search.trim().toLowerCase()
    return sections.filter((sec) => {
      if (stageFilter !== 'ALL' && sec.stage !== stageFilter) return false
      if (q) {
        const hay = `${sec.stage} ${sec.title} ${sec.body}`.toLowerCase()
        if (!hay.includes(q)) return false
      }
      return true
    })
  }, [sections, stageFilter, search])

  const toggleCollapse = (id) => {
    setCollapsedIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  const jumpToSection = (id) => {
    setActiveId(id)
    setCollapsedIds((prev) => {
      if (!prev.has(id)) return prev
      const next = new Set(prev)
      next.delete(id)
      return next
    })
    const el = document.getElementById(id)
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const handleOpenRaw = () => {
    setRawLog(logMarkdown || '')
    setEditingRaw(true)
  }

  const handleSaveRaw = async () => {
    await onSaveRawMarkdown(rawLog)
    setEditingRaw(false)
  }

  return (
    <div className="space-y-4">
      {/* Top action & filter bar */}
      <div className="bg-white border border-stone-200 rounded-xl p-3 shadow-xs flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <BookOpen className="w-4 h-4 text-amber-600" />
          <span className="text-xs font-semibold text-stone-800">
            {docTitle || 'ITERATION_LOG.md'}
          </span>
          <span className="text-[11px] text-stone-400 font-mono">
            ({filteredSections.length}/{sections.length} 节)
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setShowAppend((v) => !v)}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 transition ${
              showAppend
                ? 'bg-amber-600 text-white'
                : 'bg-stone-900 text-white hover:bg-stone-800'
            }`}
          >
            <Plus className="w-3.5 h-3.5" /> 追加日志
          </button>
          {editingRaw ? (
            <>
              <button
                type="button"
                onClick={handleSaveRaw}
                className="px-3 py-1.5 rounded-lg bg-emerald-600 text-white text-xs font-medium hover:bg-emerald-700"
              >
                保存全文
              </button>
              <button
                type="button"
                onClick={() => setEditingRaw(false)}
                className="px-2.5 py-1.5 rounded-lg border border-stone-200 text-xs text-stone-600 hover:bg-stone-50"
              >
                取消
              </button>
            </>
          ) : (
            <button
              type="button"
              onClick={handleOpenRaw}
              className="px-2.5 py-1.5 rounded-lg border border-stone-200 text-xs text-stone-600 hover:bg-stone-50 flex items-center gap-1"
            >
              <Edit3 className="w-3.5 h-3.5" /> 编辑原文
            </button>
          )}
        </div>
      </div>

      {showAppend && (
        <form
          onSubmit={async (e) => {
            await onSubmitLogAppend(e)
            setShowAppend(false)
          }}
          className="bg-white border border-amber-200 rounded-xl p-4 shadow-xs space-y-3"
        >
          <div className="font-semibold text-sm text-stone-900">快速追加迭代日志</div>
          <div className="grid grid-cols-1 md:grid-cols-4 gap-2">
            <input
              value={logForm.stage}
              onChange={(e) => setLogForm({ ...logForm, stage: e.target.value })}
              placeholder="阶段 M3.8.2"
              className="px-2.5 py-1.5 text-sm border border-stone-200 rounded-lg"
            />
            <input
              required
              value={logForm.title}
              onChange={(e) => setLogForm({ ...logForm, title: e.target.value })}
              placeholder="迭代标题"
              className="md:col-span-2 px-2.5 py-1.5 text-sm border border-stone-200 rounded-lg"
            />
            <input
              value={logForm.metrics}
              onChange={(e) => setLogForm({ ...logForm, metrics: e.target.value })}
              placeholder="关键指标（如 MAE 2.37, SSIM 0.935）"
              className="px-2.5 py-1.5 text-sm border border-stone-200 rounded-lg"
            />
          </div>
          <textarea
            required
            rows={3}
            value={logForm.summary}
            onChange={(e) => setLogForm({ ...logForm, summary: e.target.value })}
            placeholder="本轮改动、发现的坑或实验结论..."
            className="w-full px-2.5 py-1.5 text-sm border border-stone-200 rounded-lg"
          />
          <div className="flex flex-wrap items-center gap-2">
            <input
              value={logForm.next_step}
              onChange={(e) => setLogForm({ ...logForm, next_step: e.target.value })}
              placeholder="下一步计划（可选）"
              className="flex-1 min-w-[200px] px-2.5 py-1.5 text-sm border border-stone-200 rounded-lg"
            />
            <button
              type="submit"
              className="px-4 py-1.5 rounded-lg bg-amber-600 text-white text-sm font-medium hover:bg-amber-700"
            >
              追加写入 ITERATION_LOG.md
            </button>
          </div>
        </form>
      )}

      {editingRaw ? (
        <div className="bg-white border border-stone-200 rounded-xl p-4 shadow-xs">
          <textarea
            rows={24}
            value={rawLog}
            onChange={(e) => setRawLog(e.target.value)}
            className="w-full font-mono text-xs p-3 border border-stone-200 rounded-lg bg-stone-50"
          />
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-4 gap-4 items-start">
          {/* Left TOC & Stage filter */}
          <div className="lg:col-span-1 bg-white border border-stone-200 rounded-xl p-3 shadow-xs space-y-3 lg:sticky lg:top-4">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-stone-400 absolute left-2.5 top-2.5" />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="搜索阶段、指标、结论..."
                className="w-full pl-8 pr-2.5 py-1.5 text-xs border border-stone-200 rounded-lg bg-stone-50/50 focus:bg-white focus:outline-none focus:border-amber-400"
              />
            </div>

            <div className="space-y-1">
              <div className="text-[11px] font-semibold text-stone-500">阶段筛选</div>
              <div className="flex flex-wrap gap-1">
                {stages.map((st) => (
                  <button
                    key={st}
                    type="button"
                    onClick={() => setStageFilter(st)}
                    className={`px-2 py-0.5 rounded-md text-[11px] transition ${
                      stageFilter === st
                        ? 'bg-amber-600 text-white font-medium'
                        : 'bg-stone-100 text-stone-600 hover:bg-stone-200'
                    }`}
                  >
                    {st === 'ALL' ? '全部' : st}
                  </button>
                ))}
              </div>
            </div>

            <div className="border-t border-stone-100 pt-2 space-y-1 max-h-[480px] overflow-y-auto">
              <div className="text-[11px] font-semibold text-stone-500 px-1 mb-1">章节目录</div>
              {filteredSections.map((sec) => {
                const isActive = activeId === sec.id
                return (
                  <button
                    key={sec.id}
                    type="button"
                    onClick={() => jumpToSection(sec.id)}
                    className={`w-full text-left px-2.5 py-2 rounded-lg text-xs transition border ${
                      isActive
                        ? 'bg-amber-50 border-amber-200 text-amber-900 font-medium'
                        : 'border-transparent hover:bg-stone-50 text-stone-700'
                    }`}
                  >
                    <div className="flex items-center gap-1.5">
                      <span className="px-1.5 py-0.5 rounded bg-stone-100 text-stone-600 font-mono text-[10px] shrink-0">
                        {sec.stage}
                      </span>
                      <span className="truncate">{sec.title}</span>
                    </div>
                    {sec.date && (
                      <div className="text-[10px] text-stone-400 mt-0.5 font-mono pl-1">
                        {sec.date}
                      </div>
                    )}
                  </button>
                )
              })}
              {filteredSections.length === 0 && (
                <div className="text-xs text-stone-400 text-center py-4">无匹配章节</div>
              )}
            </div>
          </div>

          {/* Right structured timeline cards */}
          <div className="lg:col-span-3 space-y-3">
            {filteredSections.length === 0 ? (
              <div className="bg-white border border-stone-200 rounded-xl p-10 text-center text-sm text-stone-400">
                未找到匹配的日志章节
              </div>
            ) : (
              filteredSections.map((sec) => {
                const isCollapsed = collapsedIds.has(sec.id)
                const isActive = activeId === sec.id
                return (
                  <div
                    id={sec.id}
                    key={sec.id}
                    className={`bg-white border rounded-xl shadow-xs overflow-hidden transition ${
                      isActive ? 'border-amber-300 ring-1 ring-amber-200' : 'border-stone-200'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => toggleCollapse(sec.id)}
                      className="w-full px-4 py-3 bg-stone-50/60 hover:bg-stone-50 flex items-center justify-between gap-3 text-left border-b border-stone-100"
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        {isCollapsed ? (
                          <ChevronRight className="w-4 h-4 text-stone-400 shrink-0" />
                        ) : (
                          <ChevronDown className="w-4 h-4 text-stone-400 shrink-0" />
                        )}
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-mono font-semibold bg-amber-100 text-amber-900 shrink-0">
                          <Tag className="w-3 h-3" />
                          {sec.stage}
                        </span>
                        <span className="text-sm font-semibold text-stone-900 truncate">
                          {sec.title}
                        </span>
                      </div>
                      {sec.date && (
                        <span className="inline-flex items-center gap-1 text-[11px] font-mono text-stone-400 shrink-0">
                          <Clock className="w-3 h-3" />
                          {sec.date}
                        </span>
                      )}
                    </button>

                    {!isCollapsed && (
                      <div className="p-4 prose prose-sm max-w-none text-stone-700">
                        <ReportMarkdown content={sec.body || '（本节暂无正文）'} />
                      </div>
                    )}
                  </div>
                )
              })
            )}
          </div>
        </div>
      )}
    </div>
  )
}
