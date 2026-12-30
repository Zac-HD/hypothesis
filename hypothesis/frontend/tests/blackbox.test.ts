import "src/utils/prototypes"

import { blackboxEstimate } from "src/components/graph/blackbox"
import {
  BlackboxCurve,
  IncidenceSummary,
  Phase,
  Report,
  StatusCounts,
} from "src/types/dashboard"
import { Test } from "src/types/test"
import {
  blackboxTimeToCover,
  extrapolate,
  formatDuration,
  fuzzingAdvantage,
  fuzzingTimeToCover,
  upperLimit,
} from "src/utils/blackbox"
import { expect, test } from "vitest"

function summary(seen: number, once = 0, twice = 0): IncidenceSummary {
  const others = seen - once - twice
  const frequencies: [number, number][] = [
    [1, once],
    [2, twice],
    [100, others],
  ]
  return { seen, once, twice, frequencies }
}

// 200 inputs, at 50 per second
const CURVE: BlackboxCurve = {
  ninputs: 200,
  elapsed_time: 4,
  behaviors: summary(12, 4, 2),
  fingerprints: summary(20, 4, 2),
  points: [
    [1, 5, 1],
    [100, 10, 15],
    [200, 12, 20],
  ],
}

function make_test(
  blackbox: BlackboxCurve | null,
  { elapsed_time = 0, behaviors = 0 } = {},
): Test {
  const reports = [
    new Report(
      elapsed_time,
      0,
      new StatusCounts(),
      behaviors,
      0,
      null,
      Phase.GENERATE,
      "a",
    ),
  ]
  return new Test(
    "key",
    "nodeid",
    [],
    [],
    new Map(),
    null,
    new Map([["a", reports]]),
    null,
    blackbox,
  )
}

test("extrapolate starts from what we saw, at the rate of discovery", () => {
  const s = summary(50, 20, 10)
  expect(extrapolate(s, 1000, 0)).toBe(50)
  // the Good-Turing estimate of the chance that the next input is new
  expect(extrapolate(s, 1000, 1) - 50).toBeCloseTo(20 / 1000, 4)
  // and the Chao2 estimate of the total
  expect(extrapolate(s, 1000, 1e9)).toBeCloseTo(50 + (0.999 * 20 ** 2) / (2 * 10))
})

test("extrapolate handles missing singletons and doubletons", () => {
  expect(extrapolate(summary(50), 1000, 1e6)).toBe(50)
  expect(extrapolate(summary(50, 0, 3), 1000, 1e6)).toBe(50)
  // one singleton isn't enough evidence of anything unseen
  expect(extrapolate(summary(50, 1, 0), 1000, 1e6)).toBe(50)
  expect(extrapolate(summary(50, 5, 0), 1000, 1e9)).toBeCloseTo(50 + 0.999 * 10)
})

test("extrapolate matches the expected coverage of a known distribution", () => {
  // the probability that each input has each of these behaviors
  const ps = Array.from({ length: 300 }, () => 0.002)
  const expected = (n: number, k: number) => {
    const choose = [1, n, (n * (n - 1)) / 2][k]
    return ps.reduce((acc, p) => acc + choose * p ** k * (1 - p) ** (n - k), 0)
  }
  const seen = (n: number) => ps.length - expected(n, 0)
  const s = summary(seen(500), expected(500, 1), expected(500, 2))
  for (const n of [600, 1000, 2000]) {
    expect(Math.abs(extrapolate(s, 500, n - 500) - seen(n))).toBeLessThan(1)
  }
})

test("no estimate without enough blackbox inputs", () => {
  const few = { ...CURVE, ninputs: 99 }
  for (const blackbox of [null, few]) {
    const t = make_test(blackbox, { elapsed_time: 1 })
    expect(blackboxEstimate(t, "inputs", 1000)).toBeNull()
    expect(fuzzingAdvantage([t])).toBeNull()
  }
})

test("estimate covers exactly the length of the campaign", () => {
  const t = make_test(CURVE)
  const inputs = blackboxEstimate(t, "inputs", 2000)!
  expect(inputs.slice(0, 4).map(r => r.behaviors)).toEqual([0, 5, 10, 12])
  expect(inputs[2].linear_elapsed_time).toBeCloseTo(2)
  const last = inputs[inputs.length - 1]
  expect(last.linear_status_counts.sum()).toBeCloseTo(2000)
  expect(last.linear_elapsed_time).toBeCloseTo(40)
  for (let i = 1; i < inputs.length; i++) {
    expect(inputs[i].linear_elapsed_time).toBeGreaterThan(
      inputs[i - 1].linear_elapsed_time,
    )
    expect(inputs[i].behaviors).toBeGreaterThanOrEqual(inputs[i - 1].behaviors)
  }

  const time = blackboxEstimate(t, "time", 20)!
  expect(time[time.length - 1].linear_elapsed_time).toBeCloseTo(20)
  expect(time[time.length - 1].linear_status_counts.sum()).toBeCloseTo(1000)
  // there's nothing to extrapolate
  expect(blackboxEstimate(t, "inputs", 200)).toHaveLength(4)
  expect(blackboxEstimate(t, "inputs", 150)).toHaveLength(3)
})

test("upperLimit", () => {
  // the exact 95% limits of a Poisson distribution
  for (const [hits, limit] of [
    [0, 3.0],
    [1, 4.74],
    [2, 6.3],
    [10, 16.96],
  ]) {
    expect(upperLimit(hits, 0)).toBeCloseTo(limit, 1)
  }
  // we're less certain if there are many that we might easily have seen only once
  expect(upperLimit(100, 100)).toBeCloseTo(100 + 1.645 * 300 ** 0.5)
})

test("time to cover as many behaviors", () => {
  // if fuzzing has found many more, they must all be things we haven't seen
  expect(blackboxTimeToCover(CURVE, 1012)).toBeCloseTo((4 * 1000) / upperLimit(4, 2))
  // or else some might be things which we've only seen rarely
  expect(blackboxTimeToCover(CURVE, 12)).toBeCloseTo((4 * 6) / upperLimit(4 + 4 + 4, 2))
  const complete = { ...CURVE, behaviors: summary(12) }
  expect(blackboxTimeToCover(complete, 13)).toBeCloseTo(4 / 3, 1)
  // it takes longer to cover more, and we're more confident with more evidence
  const more = { ...CURVE, ninputs: 2000, elapsed_time: 40 }
  let previous = 0
  for (let k = 1; k < 20; k++) {
    const time = blackboxTimeToCover(CURVE, k)
    expect(time).toBeGreaterThan(previous)
    expect(blackboxTimeToCover(more, k)).toBeGreaterThan(time)
    previous = time
  }
})

test("time to cover is at most the average for a known distribution", () => {
  // one behavior in every input, and one in each thousand inputs, seen as often as we'd
  // expect. The average time to see both is 1000 inputs.
  for (const n of [1000, 10_000, 1_000_000]) {
    const k = n / 1000
    const behaviors: IncidenceSummary = {
      seen: 2,
      once: k === 1 ? 1 : 0,
      twice: 0,
      frequencies: [
        [k, 1],
        [n, 1],
      ],
    }
    const time = blackboxTimeToCover(
      { ...CURVE, ninputs: n, elapsed_time: n, behaviors },
      2,
    )
    expect(time).toBeLessThan(1000)
    expect(time).toBeGreaterThan(k >= 1000 ? 900 : 100)
  }
})

test("fuzzing time doesn't count time since the last new behavior", () => {
  const reports = [
    [0, 0],
    [2, 5],
    [3, 9],
    [100, 9],
  ].map(
    ([elapsed, behaviors]) =>
      new Report(
        elapsed,
        elapsed,
        new StatusCounts(),
        behaviors,
        0,
        null,
        Phase.GENERATE,
        "a",
      ),
  )
  const t = new Test(
    "key",
    "nodeid",
    [],
    [],
    new Map(),
    null,
    new Map([["a", reports]]),
    null,
  )
  expect(fuzzingTimeToCover(t)).toBe(3)
  expect(
    fuzzingTimeToCover(
      new Test("key", "nodeid", [], [], new Map(), null, new Map(), null),
    ),
  ).toBe(0)
})

test("advantage is the total for tests with an estimate", () => {
  const ahead = make_test(CURVE, { elapsed_time: 5, behaviors: 112 })
  const saturated = make_test(CURVE, { elapsed_time: 10, behaviors: 10 })
  const unknown = make_test(null, { elapsed_time: 100, behaviors: 50 })
  const advantage = fuzzingAdvantage([ahead, saturated, unknown])!
  expect(advantage.ntests).toBe(2)
  expect(advantage.fuzzingTime).toBe(15)
  expect(advantage.blackboxTime).toBeCloseTo(
    blackboxTimeToCover(CURVE, 112) + blackboxTimeToCover(CURVE, 10),
  )
})

test("formatDuration", () => {
  expect(formatDuration(0.35)).toBe("less than a second")
  expect(formatDuration(1)).toBe("1 second")
  expect(formatDuration(59.9)).toBe("59 seconds")
  expect(formatDuration(60)).toBe("1 minute")
  expect(formatDuration(5.55 * 3600)).toBe("5.5 hours")
  expect(formatDuration(12.7 * 24 * 3600)).toBe("12 days")
  expect(formatDuration(5000 * 365 * 24 * 3600)).toBe("5,000 years")
})
