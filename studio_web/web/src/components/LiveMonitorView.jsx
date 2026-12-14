import React, { useEffect, useRef, useState } from 'react'
import {
  Activity,
  ArrowLeft,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Pause,
  Play,
  Radio,
  RefreshCw,
  Terminal,
  XCircle,
} from 'lucide-react'
import { libraryApi } from '../api'

const PAINT_CMDS = new Set([
  'stroke', 'hatch', 'dabs', 'wash', 'strands', 'smudge', 'technique',
  'impasto', 'watercolor_bleed', 'ink_wash', 'xuan_diffuse', 'fill_shape',
  'shade_region', 'shade_regions', 'glow', 'batch_script', 'paint_underlay',
  'pt_paint', 'sketch_underdrawing', 'paint_watercolor_wash',
])

const REVIEW_CMDS = new Set(['checkpoint', 'inspect', 'region', 'qa-log', 'finish', 'extract-face'])

function cmdBadgeClass(cmd, ok) {
  if (!ok) return 'bg-rose-500/20 text-rose-300 border-rose-500/40'
  if (PAINT_CMDS.has(cmd)) return 'bg-amber-500/20 text-amber-300 border-amber-500/40'
  if (REVIEW_CMDS.has(cmd)) return 'bg-sky-500/20 text-sky-300 border-sky-500/40'
  return 'bg-stone-700/70 text-stone-200 border-stone-600'
}

export default function LiveMonitorView({ onBack }) {
  const [data, setData] = useState(null)
  const [selectedKey, setSelectedKey] = useState('')
  const [paused, setPaused] = useState(false)
  const [autoScroll, setAutoScroll] = useState(true)
  const [expandedIdx, setExpandedIdx] = useState(null)
  const [tick, setTick] = useState(0)
  const [imgErr, setImgErr] = useState(false)
  const logEndRef = useRef(null)

  const fetchStream = () => {
    const [pidStr, ...sidParts] = selectedKey ? selectedKey.split(':') : []
    const pid = pidStr ? Number(pidStr) : null
    const sid = sidParts.length ? sidParts.join(':') : null
    libraryApi
      .liveStream(pid, sid, 100)
      .then((res) => {
        setData(res)
        if (!selectedKey && res?.selected) {
          setSelectedKey(`${res.selected.pid}:${res.selected.sessionId}`)
        }
        setTick((t) => t + 1)
        setImgErr(false)
      })
      .catch(() => {})
  }

  useEffect(() => {
    fetchStream()
    if (paused) return
    const timer = setInterval(fetchStream, 1000)
    return () => clearInterval(timer)
  }, [selectedKey, paused])

  const events = data?.events || []
  useEffect(() => {
    if (autoScroll && !paused && logEndRef.current) {
      logEndRef.current.scrollIntoView({ behavior: 'smooth', block: 'end' })
    }
  }, [events.length, autoScroll, paused])

  const daemons = data?.daemons || []
  const allSessions = daemons.flatMap((d) =>
    (d.sessions || []).map((s) => ({
      key: `${d.pid}:${s.sessionId}`,
      pid: d.pid,
      port: d.port,
      sessionId: s.sessionId,
      frames: s.frames,
      activeDrawing: s.activeDrawing,
    }))
  )

  const sel = data?.selected
  const previewUrl = sel
    ? libraryApi.daemonPreviewUrl(sel.pid, sel.sessionId, tick)
    : null

  return (
    <div className="h-screen w-screen flex flex-col bg-stone-950 text-stone-100 overflow-hidden">
      {/* Top Bar */}
      <header className="shrink-0 h-12 px-3 md:px-4 border-b border-stone-800 bg-stone-900/95 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          {onBack && (
            <button
              onClick={onBack}
              className="p-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-stone-200 shrink-0"
              title="返回主画室"
            >
              <ArrowLeft className="w-4 h-4" />
            </button>
          )}
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-400 shrink-0">
            <Radio className={`w-3.5 h-3.5 ${paused ? '' : 'animate-pulse'}`} />
            实时直连
          </span>
          {allSessions.length > 0 ? (
            <select
              value={selectedKey || (sel ? `${sel.pid}:${sel.sessionId}` : '')}
              onChange={(e) => {
                setSelectedKey(e.target.value)
                setExpandedIdx(null)
              }}
              className="bg-stone-800 border border-stone-700 text-stone-100 text-xs rounded-lg px-2 py-1 max-w-[170px] sm:max-w-xs truncate"
            >
              {allSessions.map((s) => (
                <option key={s.key} value={s.key}>
                  {s.sessionId} ({s.frames}帧 · :{s.port})
                </option>
              ))}
            </select>
          ) : (
            <span className="text-xs text-stone-400 truncate">暂无活跃会话</span>
          )}
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {sel && (
            <span className="hidden sm:inline-block text-[11px] font-mono px-2 py-0.5 rounded bg-stone-800 text-stone-300 border border-stone-700">
              {sel.frames} 帧 · :{sel.port}
            </span>
          )}
          <button
            onClick={() => setPaused((p) => !p)}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-medium border ${
              paused
                ? 'bg-amber-500/20 text-amber-300 border-amber-500/40'
                : 'bg-stone-800 text-stone-200 border-stone-700 hover:bg-stone-700'
            }`}
          >
            {paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
            {paused ? '继续' : '暂停'}
          </button>
          <button
            onClick={fetchStream}
            className="p-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-stone-200 border border-stone-700"
            title="立即刷新"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        </div>
      </header>

      {/* Split View: Mobile top/bottom 50%-50%, Desktop left/right */}
      <div className="flex-1 min-h-0 flex flex-col md:flex-row">
        {/* Canvas Half */}
        <section className="h-[46%] md:h-full md:w-1/2 shrink-0 border-b md:border-b-0 md:border-r border-stone-800 bg-stone-900/60 flex flex-col relative">
          <div className="flex-1 min-h-0 flex items-center justify-center p-2 md:p-4">
            {previewUrl && !imgErr ? (
              <img
                src={previewUrl}
                alt={sel?.sessionId || 'live'}
                onError={() => setImgErr(true)}
                className="max-w-full max-h-full object-contain rounded-lg shadow-2xl bg-stone-950"
              />
            ) : (
              <div className="text-center space-y-1.5 text-stone-400 text-xs px-4">
                <Activity className="w-6 h-6 mx-auto text-stone-600" />
                <div>{sel ? '画布已开启，等待首笔落盘/渲染…' : '当前没有运行中的绘画会话'}</div>
                {sel?.outDir && (
                  <div className="font-mono text-[10px] text-stone-500 break-all">{sel.outDir}</div>
                )}
              </div>
            )}
          </div>
          {sel && (
            <div className="px-3 py-1.5 bg-stone-950/80 border-t border-stone-800/80 flex items-center justify-between text-[11px] font-mono text-stone-400">
              <span className="truncate">
                {sel.activeDrawing ? '● 引擎实时绘制中' : '○ 等待下一条指令'} · {sel.sessionId}
              </span>
              <span className="shrink-0">{sel.frames} 帧</span>
            </div>
          )}
        </section>

        {/* Firsthand Tool Call Stream Half */}
        <section className="flex-1 min-h-0 flex flex-col bg-stone-950">
          <div className="shrink-0 px-3 py-2 border-b border-stone-800 bg-stone-900/40 flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0">
              <Terminal className="w-3.5 h-3.5 text-amber-400 shrink-0" />
              <span className="text-xs font-semibold text-stone-200 truncate">
                一手工具调用流 ({events.length})
              </span>
              {data?.logFile && (
                <span className="hidden lg:inline text-[10px] font-mono text-stone-500 truncate">
                  {data.logFile.split('/').slice(-2).join('/')}
                </span>
              )}
            </div>
            <label className="inline-flex items-center gap-1.5 text-[11px] text-stone-400 cursor-pointer shrink-0">
              <input
                type="checkbox"
                checked={autoScroll}
                onChange={(e) => setAutoScroll(e.target.checked)}
                className="rounded border-stone-700 bg-stone-800 text-amber-500"
              />
              自动滚到底部
            </label>
          </div>

          <div className="flex-1 min-h-0 overflow-y-auto p-2.5 space-y-1.5 font-mono text-xs">
            {events.length === 0 ? (
              <div className="text-center text-stone-500 py-10 text-xs">
                暂无工具调用日志，等待 AI 发出第一条 brush_cli.py 指令…
              </div>
            ) : (
              events.map((ev, idx) => {
                const isExp = expandedIdx === idx
                return (
                  <div
                    key={`${ev.time || ''}-${idx}`}
                    onClick={() => setExpandedIdx(isExp ? null : idx)}
                    className="rounded-lg border border-stone-800/90 bg-stone-900/70 hover:border-stone-700 px-2.5 py-2 cursor-pointer transition-colors"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        {isExp ? (
                          <ChevronDown className="w-3.5 h-3.5 text-stone-500 shrink-0" />
                        ) : (
                          <ChevronRight className="w-3.5 h-3.5 text-stone-500 shrink-0" />
                        )}
                        <span className="text-[10px] text-stone-500 shrink-0">
                          {(ev.time || '').slice(11, 19)}
                        </span>
                        <span
                          className={`text-[10px] px-1.5 py-0.5 rounded border font-semibold shrink-0 ${cmdBadgeClass(
                            ev.cmd,
                            ev.ok !== false
                          )}`}
                        >
                          {ev.cmd || ev.tool}
                        </span>
                        <span className="text-[10px] text-amber-300/90 shrink-0">
                          {ev.ai || ''}
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        {typeof ev.elapsed_s === 'number' && (
                          <span className="text-[10px] text-stone-400">{ev.elapsed_s.toFixed(2)}s</span>
                        )}
                        {ev.ok === false ? (
                          <XCircle className="w-3.5 h-3.5 text-rose-400" />
                        ) : (
                          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                        )}
                      </div>
                    </div>

                    {ev.args && (
                      <div className={`mt-1 text-[11px] text-stone-300 break-all ${isExp ? '' : 'line-clamp-2'}`}>
                        {ev.args}
                      </div>
                    )}

                    {isExp && ev.summary && (
                      <pre className="mt-2 p-2 rounded bg-stone-950 border border-stone-800 text-[10px] text-emerald-300/90 whitespace-pre-wrap break-all overflow-x-auto">
                        {ev.summary}
                      </pre>
                    )}
                  </div>
                )
              })
            )}
            <div ref={logEndRef} />
          </div>
        </section>
      </div>
    </div>
  )
}
