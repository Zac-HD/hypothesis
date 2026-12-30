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
 * An upper limit, with 95% confidence, on how often we'd expect to see some set of rare
 * things in as many inputs again, having seen them `hits` times. For the things we haven't
 * seen yet we expect that to be `once`, how many we've seen exactly once (Good-Turing).
 *
 * For small counts this is the limit for a Poisson distribution, using Byar's
 * approximation. For large counts it's from Esty 1983, "A normal limit law for a
 * nonparametric estimator of the coverage of a random sample", which allows for the
 * variance in how much is left to see.
 */
export function upperLimit(hits: number, twice: number): number {
  const z = 1.645
  const k = hits + 1
  return Math.max(
    k * (1 - 1 / (9 * k) + z / (3 * Math.sqrt(k))) ** 3,
    hits + z * Math.sqrt(hits + 2 * twice),
  )
}

/**
 * The least time in seconds we'd expect it to take to cover this many behaviors, if we
 * generated every input from scratch, with 95% confidence.
 *
 * `extrapolate` can't tell us this, because it only estimates how many behaviors are
 * within reach, and fuzzing often finds more than that. Instead, note that to see `k`
 * behaviors we have to see `k - j` which aren't among the `j` most common, for any `j`.
 * That takes at least `k - j` hits on any of those, and we know how rare they are.
 */
export function blackboxTimeToCover(curve: BlackboxCurve, behaviors: number): number {
  const { seen, once, twice, frequencies } = curve.behaviors
  let ninputs = 0
  // how many behaviors aren't among the j most common, and how often we've seen them
  let rarer = 0
  let hits = once
  const consider = () => {
    const j = seen - rarer
    if (j < behaviors) {
      const limit = upperLimit(hits, twice)
      ninputs = Math.max(ninputs, (curve.ninputs * (behaviors - j)) / limit)
    }
  }
  consider()
  for (const [n, count] of frequencies) {
    for (let i = 0; i < count; i++) {
      rarer += 1
      hits += n
      consider()
    }
  }
  return (ninputs * curve.elapsed_time) / curve.ninputs
}

/**
 * How many seconds of fuzzing it took to cover as many behaviors as we have now. We don't
 * count the time since then, or we'd seem to do worse the longer we spend confirming that
 * there's little left to find.
 */
export function fuzzingTimeToCover(test: Test): number {
  const index = test.linear_reports.findIndex(r => r.behaviors >= test.behaviors)
  return index === -1 ? 0 : test.linear_elapsed_time(null)[index]
}

export interface Advantage {
  // how many tests we have an estimate for. The times are the totals for only those.
  ntests: number
  fuzzingTime: number
  // the least it would take to cover as much of each test without mutation
  blackboxTime: number
}

export function fuzzingAdvantage(tests: Test[]): Advantage | null {
  const advantage = { ntests: 0, fuzzingTime: 0, blackboxTime: 0 }
  for (const test of tests) {
    if (!test.blackbox || test.blackbox.ninputs < MIN_BLACKBOX_INPUTS) continue
    advantage.ntests += 1
    advantage.fuzzingTime += fuzzingTimeToCover(test)
    advantage.blackboxTime += blackboxTimeToCover(test.blackbox, test.behaviors)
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
  if (seconds < 1) return "less than a second"
  const [unit, size] = UNITS.find(([_, size]) => seconds >= size)!
  const value = formatRoughly(seconds / size)
  return `${value} ${unit}${value === "1" ? "" : "s"}`
}
