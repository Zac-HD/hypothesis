import { Status, StatusCounts } from "src/types/dashboard"
import { Test } from "src/types/test"
import { extrapolate, MIN_BLACKBOX_INPUTS } from "src/utils/blackbox"

import { GraphReport } from "./types"

const EXTRAPOLATED_POINTS = 50

/**
 * The coverage we estimate that this test would have if every input was generated from
 * scratch, from none until `end`, which is either inputs or seconds.
 *
 * Returns null if we don't have enough data for an estimate.
 */
export function blackboxEstimate(
  test: Test,
  axis: "time" | "inputs",
  end: number,
): GraphReport[] | null {
  const curve = test.blackbox
  if (!curve || curve.ninputs < MIN_BLACKBOX_INPUTS) {
    return null
  }

  const secondsPerInput = curve.elapsed_time / curve.ninputs
  const point = (ninputs: number, behaviors: number, fingerprints: number) =>
    new GraphReport(
      test.nodeid,
      new StatusCounts(new Map([[Status.VALID, ninputs]])),
      ninputs * secondsPerInput,
      behaviors,
      fingerprints,
      "",
      0,
    )

  const endInputs = axis === "inputs" ? end : end / secondsPerInput
  const points = [point(0, 0, 0)]
  for (const [ninputs, behaviors, fingerprints] of curve.points) {
    if (ninputs <= endInputs) {
      points.push(point(ninputs, behaviors, fingerprints))
    }
  }

  if (Number.isFinite(endInputs) && endInputs > curve.ninputs) {
    // evenly spaced on a log scale, which is also smooth enough on a linear one
    const ratio = endInputs / curve.ninputs
    for (let i = 1; i <= EXTRAPOLATED_POINTS; i++) {
      const ninputs = curve.ninputs * ratio ** (i / EXTRAPOLATED_POINTS)
      const extra = ninputs - curve.ninputs
      points.push(
        point(
          ninputs,
          extrapolate(curve.behaviors, curve.ninputs, extra),
          extrapolate(curve.fingerprints, curve.ninputs, extra),
        ),
      )
    }
  }
  return points
}
