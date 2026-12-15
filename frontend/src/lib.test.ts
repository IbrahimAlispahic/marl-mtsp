import { describe, expect, it } from 'vitest'
import type { Frame } from './api'
import {
  boxStats,
  deepMerge,
  appendFrames,
  ema,
  fmtSI,
  fmtTime,
  fieldKind,
  flatten,
  formatField,
  getAlgoUi,
  groupFields,
  mergeSeries,
  nearest,
  parseField,
  parseGrid,
  playerTick,
  presetOf,
  setAlgoUi,
  setPath,
  toCanvas,
  toWorld,
} from './lib'

describe('ema', () => {
  it('is identity at alpha 0 and constant on constant input', () => {
    expect(ema([1, 2, 3], 0)).toEqual([1, 2, 3])
    for (const v of ema([5, 5, 5, 5], 0.9)) expect(v).toBeCloseTo(5)
  })
  it('debiases the first point and lags behind a step', () => {
    const s = ema([0, 10, 10], 0.5)
    expect(s[0]).toBe(0)
    expect(s[1]).toBeCloseTo(10 * 0.5 / 0.75) // (0.5*0.5*0 + 0.5*10) / (1-0.25)
    expect(s[2]! > s[1]! && s[2]! < 10).toBe(true)
  })
  it('passes nulls through', () => {
    expect(ema([1, null, 3], 0.5)[1]).toBeNull()
  })
})

describe('mergeSeries', () => {
  it('appends only newer steps', () => {
    expect(mergeSeries([[1, 1], [2, 2]], [[2, 9], [3, 3]])).toEqual([[1, 1], [2, 2], [3, 3]])
    expect(mergeSeries(undefined, [[1, 1]])).toEqual([[1, 1]])
  })
})

describe('boxStats', () => {
  it('matches numpy linear quantiles', () => {
    const b = boxStats([7, 1, 3, 5, 9])!
    expect(b).toMatchObject({ min: 1, q1: 3, median: 5, q3: 7, max: 9, n: 5 })
    const c = boxStats([1, 2, 3, 4])!
    expect(c.q1).toBeCloseTo(1.75)
    expect(c.median).toBeCloseTo(2.5)
    expect(c.q3).toBeCloseTo(3.25)
  })
  it('handles empty and single', () => {
    expect(boxStats([])).toBeNull()
    expect(boxStats([4])).toMatchObject({ min: 4, q1: 4, median: 4, q3: 4, max: 4 })
  })
})

describe('coordinates', () => {
  const v = { size: 520, pad: 10 }
  it('flips y and round-trips', () => {
    expect(toCanvas(v, 0, 0)).toEqual([10, 510])
    expect(toCanvas(v, 1, 1)).toEqual([510, 10])
    const [x, y] = toWorld(v, ...toCanvas(v, 0.3, 0.8))
    expect(x).toBeCloseTo(0.3)
    expect(y).toBeCloseTo(0.8)
  })
  it('finds nearest point within radius', () => {
    const pts: [number, number][] = [[0.1, 0.1], [0.5, 0.5], [0.52, 0.5]]
    expect(nearest(pts, [0.515, 0.5], 0.05)).toBe(2)
    expect(nearest(pts, [0.9, 0.9], 0.05)).toBe(-1)
  })
})

describe('playerTick', () => {
  it('advances by speed*dt and stops at the end', () => {
    expect(playerTick(0, 0.5, 10, 100)).toEqual({ pos: 5, done: false })
    expect(playerTick(98, 1, 10, 100)).toEqual({ pos: 99, done: true })
    expect(playerTick(0, 1, 10, 0).done).toBe(true)
  })
})

describe('grid + presets', () => {
  it('parses NxM lists', () => {
    expect(parseGrid('1x5, 4x20 8X40')).toEqual([[1, 5], [4, 20], [8, 40]])
    expect(() => parseGrid('4-20')).toThrow()
  })
  it('extracts preset ids from run names', () => {
    expect(presetOf('abl_target_update_soft', ['target_update', 'per'])).toBe('target_update')
    expect(presetOf('abl_dqn_vs_reinforce_dqn_full', ['soft_update', 'dqn_vs_reinforce'])).toBe('dqn_vs_reinforce')
    expect(presetOf('abl_per_on', [])).toBe('per')
    expect(presetOf('dqn_general', [])).toBeNull()
  })
})

describe('config form mapping', () => {
  const defaults = {
    name: 'dqn_run',
    algo: 'dqn',
    wall_time_s: null,
    warm_start: null,
    eval_configs: [[1, 5], [4, 20]],
    env: { action_set: 9, step_size: 0.01 },
    curriculum: { enabled: true, n_agents: [1, 6] },
    net: { arch: 'mlp', hidden: [256, 256] },
    dqn: { lr: 0.001, lr_final: null, double: true, target_update: 'soft', dueling: false },
    reinforce: { lr: 0.0003 },
  }

  it('flattens to leaf paths and infers field kinds', () => {
    const flat = Object.fromEntries(flatten(defaults))
    expect(flat['net.hidden']).toEqual([256, 256])
    expect(fieldKind('net.hidden', flat['net.hidden'])).toBe('numlist')
    expect(fieldKind('eval_configs', flat['eval_configs'])).toBe('pairs')
    expect(fieldKind('curriculum.enabled', true)).toBe('bool')
    expect(fieldKind('wall_time_s', null)).toBe('nullable-number')
    expect(fieldKind('env.action_set', 9)).toBe('enum')
    expect(fieldKind('warm_start', null)).toBe('model')
  })

  it('round-trips values through format/parse', () => {
    for (const [p, v] of flatten(defaults)) {
      const k = fieldKind(p, v)
      if (k === 'enum' || k === 'bool') continue
      expect(parseField(k, formatField(k, v))).toEqual(v)
    }
    expect(parseField('nullable-number', '')).toBeNull()
    expect(() => parseField('number', 'abc')).toThrow()
  })

  it('sets nested paths immutably', () => {
    const c = setPath(defaults, 'dqn.lr', 0.01)
    expect(c.dqn.lr).toBe(0.01)
    expect(defaults.dqn.lr).toBe(0.001)
    expect(c.env).toBe(defaults.env)
  })

  it('maps the 3-way algo choice', () => {
    expect(getAlgoUi(defaults)).toBe('ddqn')
    const plain = setAlgoUi(defaults, 'dqn')
    expect(plain.algo).toBe('dqn')
    expect(plain.dqn.double).toBe(false)
    expect(getAlgoUi(setAlgoUi(plain, 'reinforce'))).toBe('reinforce')
  })

  it('merges partial YAML configs onto defaults', () => {
    const m = deepMerge(defaults, { name: 'x', dqn: { prioritized: true } })
    expect(m.name).toBe('x')
    expect(m.dqn).toMatchObject({ lr: 0.001, prioritized: true })
  })

  it('puts every field (except algo) in exactly one group', () => {
    const groups = groupFields(defaults)
    const all = groups.flatMap((g) => g.paths)
    expect(all.sort()).toEqual(flatten(defaults).map(([p]) => p).filter((p) => p !== 'algo').sort())
    expect(groups.find((g) => g.title === 'Ablation toggles')!.paths).toContain('dqn.double')
    expect(groups.find((g) => g.title === 'Network')!.paths).toContain('dqn.dueling')
  })
})

describe('appendFrames', () => {
  const f = (step: number) => ({ step }) as Frame
  it('accepts one frame or a list of frames per policy and drops stale steps', () => {
    const h: Frame[][] = [[f(0)]]
    appendFrames(h, [f(1), f(1)])
    expect(h.map((x) => x.map((y) => y.step))).toEqual([[0, 1], [1]])
    appendFrames(h, [[f(2), f(3), f(4)], [f(1), f(2)]])
    expect(h.map((x) => x.map((y) => y.step))).toEqual([[0, 1, 2, 3, 4], [1, 2]])
    appendFrames(h, [f(4)]) // e.g. the final frame repeated in "done"
    expect(h[0].length).toBe(5)
  })
})

describe('fmtTime', () => {
  it('treats offset-less timestamps as UTC and renders local time', () => {
    const local = fmtTime('2026-01-02T03:04:05')
    expect(local).toBe(fmtTime('2026-01-02T03:04:05+00:00'))
    const d = new Date(Date.UTC(2026, 0, 2, 3, 4, 5))
    expect(local).toContain(`${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}:05`)
    expect(fmtTime(null)).toBe('–')
  })
})

describe('fmtSI', () => {
  it('compacts axis numbers', () => {
    expect([fmtSI(1_500_000), fmtSI(2000), fmtSI(500_000), fmtSI(0.5), fmtSI(-2500)]).toEqual(['1.5M', '2k', '500k', '0.5', '-2.5k'])
  })
})
