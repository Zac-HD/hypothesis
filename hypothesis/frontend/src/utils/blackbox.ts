import { BlackboxCurve, IncidenceSummary } from "src/types/dashboard"
import { Test } from "src/types/test"

// with fewer inputs than this, any estimate is mostly noise
export const MIN_BLACKBOX_INPUTS = 100

/**
 * Estimate how many things we would have seen after `extra` more inputs, given the
 * `summary` of what we saw in the first `ninputs`.
 *
 * This is the standard estimator for species accumulation curves, from equation 18
 * of Chao et al. 2014, "Rarefaction and extrapolation with Hill numbers", using the
 * Chao2 estimate of how many things we are yet to see. It assumes that inputs are
 * independent and identically distributed, so it's only valid for blackbox inputs.
 */
export function extrapolate(
  summary: IncidenceSummary,
  ninputs: number,
  extra: number,
): number {
  const { seen, once, twice } = summary
  const unseen =
    ((ninputs - 1) / ninputs) *
    (twice > 0 ? once ** 2 / (2 * twice) : (once * (once - 1)) / 2)
  if (unseen === 0) {
    return seen
  }
  return seen + unseen * (1 - (1 - once / (ninputs * unseen + once)) ** extra)
}

/**
 * The least time in seconds we'd expect it to take to cover this many behaviors, if we
 * generated every input from scratch.
 *
 * `extrapolate` can't tell us this, because it only estimates how many behaviors are
 * within reach, and fuzzing often finds more than that. But the rate at which we
 * discover behaviors can only fall, so it takes at least as long as it would at the
 * latest rate. We estimate that from how many behaviors we've seen exactly once, plus
 * one so that we don't exaggerate if that was luck.
 */
export function blackboxTimeToCover(curve: BlackboxCurve, behaviors: number): number {
  const secondsPerInput = curve.elapsed_time / curve.ninputs
  // the points are averages, so might never quite reach the total
  const reached = curve.points.find(point => point[1] >= behaviors - 0.5)
  if (reached) {
    return reached[0] * secondsPerInput
  }
  const missing = behaviors - curve.behaviors.seen
  const inputsPerBehavior = curve.ninputs / (curve.behaviors.once + 1)
  return (curve.ninputs + missing * inputsPerBehavior) * secondsPerInput
}

export interface Advantage {
  // how many tests we have an estimate for, and the total time for only those
  ntests: number
  fuzzingTime: number
  // the least it would take to cover as much of each test without mutation
  blackboxTime: number
  // whether we've covered anything which our inputs from scratch did not
  coversMore: boolean
}

export function fuzzingAdvantage(tests: Test[]): Advantage | null {
  const advantage = { ntests: 0, fuzzingTime: 0, blackboxTime: 0, coversMore: false }
  for (const test of tests) {
    if (!test.blackbox || test.blackbox.ninputs < MIN_BLACKBOX_INPUTS) continue
    advantage.ntests += 1
    advantage.fuzzingTime += test.elapsed_time(null)
    advantage.blackboxTime += blackboxTimeToCover(test.blackbox, test.behaviors)
    advantage.coversMore ||= test.behaviors > test.blackbox.behaviors.seen
  }
  return advantage.fuzzingTime > 0 ? advantage : null
}

const UNITS: [string, number][] = [
  ["year", 365 * 24 * 60 * 60],
  ["day", 24 * 60 * 60],
  ["hour", 60 * 60],
  ["minute", 60],
  ["second", 1],
]

// one decimal place for small numbers, and never rounded up
export function formatRoughly(value: number): string {
  return (value < 10 ? Math.floor(value * 10) / 10 : Math.floor(value)).toLocaleString()
}

export function formatDuration(seconds: number): string {
  const [unit, size] = UNITS.find(([_, size]) => seconds >= size) ?? ["second", 1]
  const value = formatRoughly(seconds / size)
  return `${value} ${unit}${value === "1" ? "" : "s"}`
}
