// Canvas drawing: simulation scene + box plots. Colours come from CSS variables so both themes work.
import type { Frame, LayoutJson, XY } from './api'
import { AGENT_COLORS, type BoxStats, type View, toCanvas } from './lib'

const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim()

/** Size the backing store to CSS size × DPR and return a context in CSS pixels. */
function prep(canvas: HTMLCanvasElement, h?: number): { ctx: CanvasRenderingContext2D; w: number; h: number } {
  const dpr = window.devicePixelRatio || 1
  const w = canvas.clientWidth || 400
  const hh = h ?? (canvas.clientHeight || w)
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(hh * dpr)) {
    canvas.width = Math.round(w * dpr)
    canvas.height = Math.round(hh * dpr)
  }
  const ctx = canvas.getContext('2d')!
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  return { ctx, w, h: hh }
}

export interface Scene {
  frame: Frame | null
  layout: LayoutJson | null // drawn when there is no frame (manual editor / before init)
  history: XY[][] // positions per step, for trails
  refRoutes: XY[][] | null
  show: { visit: boolean; collision: boolean; assign: boolean; routes: boolean }
  selected: number
  visitR: number
  collisionR: number
  label?: string
}

const TRAIL = 150

export function drawScene(canvas: HTMLCanvasElement, sc: Scene): View {
  const { ctx, w } = prep(canvas)
  const v: View = { size: w, pad: 8 }
  const P = (p: XY) => toCanvas(v, p[0], p[1])
  const R = (r: number) => r * (w - 2 * v.pad)

  ctx.fillStyle = css('--canvas-bg')
  ctx.fillRect(0, 0, w, w)
  ctx.strokeStyle = css('--grid')
  ctx.lineWidth = 1
  ctx.beginPath()
  for (let i = 0; i <= 10; i++) {
    const [x0, y0] = P([i / 10, 0])
    const [x1, y1] = P([i / 10, 1])
    ctx.moveTo(x0, y0)
    ctx.lineTo(x1, y1)
    const [a0, b0] = P([0, i / 10])
    const [a1, b1] = P([1, i / 10])
    ctx.moveTo(a0, b0)
    ctx.lineTo(a1, b1)
  }
  ctx.stroke()

  const f = sc.frame
  const agents = f?.positions ?? sc.layout?.agents ?? []
  const targets = f?.targets ?? sc.layout?.targets ?? []
  const color = (i: number) => AGENT_COLORS[i % AGENT_COLORS.length]

  if (sc.show.routes && sc.refRoutes) {
    ctx.setLineDash([4, 4])
    ctx.lineWidth = 1.2
    sc.refRoutes.forEach((route, i) => {
      if (route.length < 2) return
      ctx.strokeStyle = color(i)
      ctx.globalAlpha = 0.55
      ctx.beginPath()
      route.forEach((p, k) => (k ? ctx.lineTo(...P(p)) : ctx.moveTo(...P(p))))
      ctx.stroke()
    })
    ctx.setLineDash([])
    ctx.globalAlpha = 1
  }

  // targets
  targets.forEach((t, j) => {
    const [x, y] = P(t)
    const visited = f?.visited[j] ?? false
    if (sc.show.visit) {
      ctx.strokeStyle = visited ? css('--visited') : css('--target')
      ctx.globalAlpha = 0.35
      ctx.beginPath()
      ctx.arc(x, y, R(sc.visitR), 0, 2 * Math.PI)
      ctx.stroke()
      ctx.globalAlpha = 1
    }
    ctx.fillStyle = visited ? css('--visited') : css('--target')
    ctx.beginPath()
    ctx.arc(x, y, 4, 0, 2 * Math.PI)
    ctx.fill()
  })

  // trails (fading)
  const hist = sc.history.slice(-TRAIL)
  ctx.lineWidth = 2
  for (let i = 0; i < agents.length; i++) {
    ctx.strokeStyle = color(i)
    for (let k = 1; k < hist.length; k++) {
      const a = hist[k - 1][i]
      const b = hist[k][i]
      if (!a || !b) continue
      ctx.globalAlpha = (k / hist.length) * 0.8
      ctx.beginPath()
      ctx.moveTo(...P(a))
      ctx.lineTo(...P(b))
      ctx.stroke()
    }
  }
  ctx.globalAlpha = 1

  // assignment lines
  if (sc.show.assign && f) {
    ctx.setLineDash([2, 3])
    ctx.lineWidth = 1
    f.assignments.forEach((t, i) => {
      if (t < 0 || !targets[t] || !agents[i]) return
      ctx.strokeStyle = color(i)
      ctx.beginPath()
      ctx.moveTo(...P(agents[i]))
      ctx.lineTo(...P(targets[t]))
      ctx.stroke()
    })
    ctx.setLineDash([])
  }

  // agents
  agents.forEach((p, i) => {
    const [x, y] = P(p)
    if (sc.show.collision) {
      ctx.strokeStyle = color(i)
      ctx.globalAlpha = 0.5
      ctx.beginPath()
      ctx.arc(x, y, R(sc.collisionR), 0, 2 * Math.PI)
      ctx.stroke()
      ctx.globalAlpha = 1
    }
    ctx.fillStyle = color(i)
    ctx.beginPath()
    ctx.arc(x, y, 7, 0, 2 * Math.PI)
    ctx.fill()
    if (i === sc.selected) {
      ctx.strokeStyle = css('--fg')
      ctx.lineWidth = 2
      ctx.beginPath()
      ctx.arc(x, y, 10, 0, 2 * Math.PI)
      ctx.stroke()
    }
    ctx.fillStyle = '#fff'
    ctx.font = 'bold 9px system-ui, sans-serif'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText(String(i), x, y + 0.5)
  })

  if (sc.label || f) {
    ctx.fillStyle = css('--fg')
    ctx.font = '12px system-ui, sans-serif'
    ctx.textAlign = 'left'
    ctx.textBaseline = 'top'
    const txt = [sc.label, f ? `t=${f.step}  ${f.n_visited}/${targets.length}` : ''].filter(Boolean).join('  ·  ')
    ctx.fillText(txt, v.pad + 4, v.pad + 4)
  }
  return v
}

export interface Box {
  label: string
  stats: BoxStats | null
  color: string
}

/** One box per policy; whiskers = min/max. */
export function drawBoxes(canvas: HTMLCanvasElement, boxes: Box[], title: string) {
  const { ctx, w, h } = prep(canvas, 220)
  const fg = css('--fg')
  const muted = css('--muted')
  ctx.clearRect(0, 0, w, h)
  const L = 44
  const T = 22
  const B = 34
  const vals = boxes.flatMap((b) => (b.stats ? [b.stats.min, b.stats.max] : []))
  ctx.fillStyle = fg
  ctx.font = '12px system-ui, sans-serif'
  ctx.textAlign = 'left'
  ctx.textBaseline = 'top'
  ctx.fillText(title, L, 4)
  if (!vals.length) return
  let lo = Math.min(...vals)
  let hi = Math.max(...vals)
  if (hi === lo) {
    lo -= 1
    hi += 1
  }
  const Y = (x: number) => T + (1 - (x - lo) / (hi - lo)) * (h - T - B)
  ctx.strokeStyle = css('--grid')
  ctx.fillStyle = muted
  ctx.textAlign = 'right'
  ctx.textBaseline = 'middle'
  ctx.font = '10px system-ui, sans-serif'
  for (let k = 0; k <= 4; k++) {
    const val = lo + ((hi - lo) * k) / 4
    ctx.beginPath()
    ctx.moveTo(L, Y(val))
    ctx.lineTo(w - 6, Y(val))
    ctx.stroke()
    ctx.fillText(String(Math.round(val)), L - 4, Y(val))
  }
  const slot = (w - L - 6) / boxes.length
  boxes.forEach((b, i) => {
    const cx = L + slot * (i + 0.5)
    const bw = Math.min(40, slot * 0.5)
    ctx.fillStyle = muted
    ctx.textAlign = 'center'
    ctx.textBaseline = 'top'
    // fit the label to its slot (full names are in the HTML legend)
    let lab = b.label
    while (lab.length > 1 && ctx.measureText(lab).width > slot - 4) lab = lab.slice(0, -1)
    ctx.fillText(lab === b.label ? lab : `${lab.slice(0, -1)}…`, cx, h - B + 6)
    const s = b.stats
    if (!s) return
    ctx.strokeStyle = b.color
    ctx.lineWidth = 1.5
    ctx.beginPath()
    ctx.moveTo(cx, Y(s.min))
    ctx.lineTo(cx, Y(s.q1))
    ctx.moveTo(cx, Y(s.q3))
    ctx.lineTo(cx, Y(s.max))
    ctx.moveTo(cx - bw / 4, Y(s.min))
    ctx.lineTo(cx + bw / 4, Y(s.min))
    ctx.moveTo(cx - bw / 4, Y(s.max))
    ctx.lineTo(cx + bw / 4, Y(s.max))
    ctx.stroke()
    ctx.globalAlpha = 0.25
    ctx.fillStyle = b.color
    ctx.fillRect(cx - bw / 2, Y(s.q3), bw, Y(s.q1) - Y(s.q3))
    ctx.globalAlpha = 1
    ctx.strokeRect(cx - bw / 2, Y(s.q3), bw, Y(s.q1) - Y(s.q3))
    ctx.lineWidth = 2.5
    ctx.beginPath()
    ctx.moveTo(cx - bw / 2, Y(s.median))
    ctx.lineTo(cx + bw / 2, Y(s.median))
    ctx.stroke()
  })
}
