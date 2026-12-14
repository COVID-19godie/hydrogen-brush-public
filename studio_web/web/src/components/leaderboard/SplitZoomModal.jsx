import React, { useEffect, useRef, useState } from 'react'
import { X, ZoomIn, ZoomOut, RotateCcw, ChevronLeft, ChevronRight, Move } from 'lucide-react'
import { filesApi } from '../../api'
import { getRefImagePath } from './refImages'

export default function SplitZoomModal({ run, runsList = [], onSelectRun, onClose }) {
  const [zoom, setZoom] = useState(1)
  const [pan, setPan] = useState({ x: 0, y: 0 })
  const [dragging, setDragging] = useState(false)
  const dragStartRef = useRef({ x: 0, y: 0, panX: 0, panY: 0 })

  const refPath = getRefImagePath(run)
  const refUrl = refPath ? filesApi.fileUrl(refPath, 'view') : null
  const outUrl = run?.image_path ? filesApi.fileUrl(run.image_path, 'view') : null

  const currentIdx = runsList.findIndex((r) => r.id === run?.id)
  const hasPrev = currentIdx > 0
  const hasNext = currentIdx >= 0 && currentIdx < runsList.length - 1

  const resetView = () => {
    setZoom(1)
    setPan({ x: 0, y: 0 })
  }

  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.key === 'Escape') onClose()
      if (e.key === 'ArrowLeft' && hasPrev && onSelectRun) onSelectRun(runsList[currentIdx - 1])
      if (e.key === 'ArrowRight' && hasNext && onSelectRun) onSelectRun(runsList[currentIdx + 1])
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [onClose, hasPrev, hasNext, currentIdx, runsList, onSelectRun])

  const handleWheel = (e) => {
    e.preventDefault()
    const delta = e.deltaY < 0 ? 1.15 : 1 / 1.15
    setZoom((z) => Math.max(0.5, Math.min(12, Number((z * delta).toFixed(3)))))
  }

  const handlePointerDown = (e) => {
    if (e.button !== 0) return
    e.currentTarget.setPointerCapture(e.pointerId)
    setDragging(true)
    dragStartRef.current = {
      x: e.clientX,
      y: e.clientY,
      panX: pan.x,
      panY: pan.y,
    }
  }

  const handlePointerMove = (e) => {
    if (!dragging) return
    setPan({
      x: dragStartRef.current.panX + (e.clientX - dragStartRef.current.x),
      y: dragStartRef.current.panY + (e.clientY - dragStartRef.current.y),
    })
  }

  const handlePointerUp = () => {
    setDragging(false)
  }

  if (!run) return null

  const imgStyle = {
    transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
    transformOrigin: 'center center',
    transition: dragging ? 'none' : 'transform 120ms ease-out',
  }

  return (
    <div
      className="fixed inset-0 z-50 bg-stone-950/90 backdrop-blur-xs flex flex-col select-none"
      role="dialog"
      aria-modal="true"
      aria-label="原图与对比图同步放大查看"
    >
      {/* Top toolbar */}
      <div className="px-4 py-2.5 bg-stone-900 border-b border-stone-800 flex flex-wrap items-center justify-between gap-3 text-stone-200">
        <div className="flex items-center gap-3 min-w-0">
          <div className="min-w-0">
            <div className="text-sm font-semibold text-white truncate">{run.name}</div>
            <div className="text-[11px] text-stone-400 font-mono flex flex-wrap items-center gap-2">
              <span>{run.commander} · {run.level} · {run.genre}</span>
              {run.mae != null && <span>MAE {run.mae}</span>}
              {run.ssim != null && <span className="text-emerald-400">SSIM {run.ssim}</span>}
              {run.hf_corr != null && <span className="text-sky-400">HF {run.hf_corr.toFixed(3)}</span>}
              {run.gzip_kb != null && <span>{run.gzip_kb} KB</span>}
            </div>
          </div>
        </div>

        {/* Zoom & navigation controls */}
        <div className="flex flex-wrap items-center gap-1.5">
          {runsList.length > 1 && onSelectRun && (
            <div className="flex items-center gap-1 mr-2 pr-2 border-r border-stone-700">
              <button
                type="button"
                disabled={!hasPrev}
                onClick={() => hasPrev && onSelectRun(runsList[currentIdx - 1])}
                className="p-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 disabled:opacity-30 text-stone-200"
                title="上一个版本 (←)"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <span className="text-xs font-mono text-stone-400 px-1">
                {currentIdx + 1}/{runsList.length}
              </span>
              <button
                type="button"
                disabled={!hasNext}
                onClick={() => hasNext && onSelectRun(runsList[currentIdx + 1])}
                className="p-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 disabled:opacity-30 text-stone-200"
                title="下一个版本 (→)"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          )}

          {[
            ['适应', 1],
            ['2x', 2],
            ['4x', 4],
            ['6x', 6],
          ].map(([label, val]) => (
            <button
              key={label}
              type="button"
              onClick={() => {
                setZoom(val)
                if (val === 1) setPan({ x: 0, y: 0 })
              }}
              className={`px-2 py-1 rounded-md text-xs font-mono transition ${
                Math.abs(zoom - val) < 0.05
                  ? 'bg-amber-600 text-white'
                  : 'bg-stone-800 text-stone-300 hover:bg-stone-700'
              }`}
            >
              {label}
            </button>
          ))}

          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.5, Number((z / 1.3).toFixed(2))))}
            className="p-1.5 rounded-md bg-stone-800 hover:bg-stone-700 text-stone-300"
            title="缩小"
          >
            <ZoomOut className="w-4 h-4" />
          </button>
          <span className="text-xs font-mono text-amber-400 w-12 text-center">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(12, Number((z * 1.3).toFixed(2))))}
            className="p-1.5 rounded-md bg-stone-800 hover:bg-stone-700 text-stone-300"
            title="放大"
          >
            <ZoomIn className="w-4 h-4" />
          </button>

          <button
            type="button"
            onClick={resetView}
            className="px-2 py-1 rounded-md bg-stone-800 hover:bg-stone-700 text-xs text-stone-300 flex items-center gap-1"
            title="重置视角"
          >
            <RotateCcw className="w-3.5 h-3.5" /> 重置
          </button>

          <button
            type="button"
            onClick={onClose}
            className="ml-2 p-1.5 rounded-lg bg-stone-800 hover:bg-rose-600 text-stone-200 transition"
            aria-label="关闭放大视图"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Left / Right Split Viewport */}
      <div className="flex-1 grid grid-cols-1 md:grid-cols-2 gap-px bg-stone-800 min-h-0">
        {/* Left: Original Reference Image */}
        <div className="relative bg-stone-950 flex flex-col min-h-0 overflow-hidden">
          <div className="absolute top-3 left-3 z-10 px-2.5 py-1 rounded-full bg-stone-900/85 border border-stone-700 text-xs font-medium text-stone-200 backdrop-blur-xs">
            原图 Reference · {run.genre}
          </div>
          <div
            onWheel={handleWheel}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            className={`flex-1 flex items-center justify-center overflow-hidden ${
              dragging ? 'cursor-grabbing' : 'cursor-grab'
            }`}
          >
            {refUrl ? (
              <img
                src={refUrl}
                alt={`原图 ${run.genre}`}
                draggable={false}
                style={imgStyle}
                className="max-w-full max-h-full object-contain pointer-events-none"
              />
            ) : (
              <div className="text-xs text-stone-500">未找到该题材原图</div>
            )}
          </div>
        </div>

        {/* Right: Generated Comparison Image */}
        <div className="relative bg-stone-950 flex flex-col min-h-0 overflow-hidden">
          <div className="absolute top-3 left-3 z-10 px-2.5 py-1 rounded-full bg-amber-950/90 border border-amber-700/60 text-xs font-medium text-amber-200 backdrop-blur-xs">
            对比图 · {run.name}
          </div>
          <div
            onWheel={handleWheel}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            className={`flex-1 flex items-center justify-center overflow-hidden ${
              dragging ? 'cursor-grabbing' : 'cursor-grab'
            }`}
          >
            {outUrl ? (
              <img
                src={outUrl}
                alt={run.name}
                draggable={false}
                style={imgStyle}
                className="max-w-full max-h-full object-contain pointer-events-none"
              />
            ) : (
              <div className="text-xs text-stone-500">暂无生成图</div>
            )}
          </div>
        </div>
      </div>

      {/* Bottom hint bar */}
      <div className="px-4 py-1.5 bg-stone-900 border-t border-stone-800 text-[11px] text-stone-400 flex items-center justify-between">
        <span className="flex items-center gap-1.5">
          <Move className="w-3.5 h-3.5 text-stone-500" />
          提示：滚轮缩放、左键拖拽可左右同步平移，精准对齐像素细节
        </span>
        <span className="font-mono">ESC 关闭{runsList.length > 1 ? ' · ←/→ 切换对比版本' : ''}</span>
      </div>
    </div>
  )
}
