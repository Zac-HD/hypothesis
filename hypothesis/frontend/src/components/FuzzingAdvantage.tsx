import { Tooltip } from "src/components/Tooltip"
import { Test } from "src/types/test"
import { formatDuration, formatRoughly, fuzzingAdvantage } from "src/utils/blackbox"

// any less than this could just be noise
const MIN_RATIO = 1.1

export function FuzzingAdvantage({ tests }: { tests: Test[] }) {
  const advantage = fuzzingAdvantage(tests)
  if (advantage === null) {
    return null
  }

  const { ntests, fuzzingTime, blackboxTime, coversMore } = advantage
  const ratio = blackboxTime / fuzzingTime
  const fuzzed = `Fuzzed${ntests > 1 ? ` ${ntests.toLocaleString()} tests` : ""} for ${formatDuration(fuzzingTime)}.`

  return (
    <div className="card fuzzing-advantage">
      {ratio >= MIN_RATIO ? (
        <>
          <div className="fuzzing-advantage__headline">
            Fuzzing is at least {formatRoughly(ratio)}× more efficient.
          </div>
          {fuzzed} It would take{" "}
          <Tooltip
            content={`at least ${formatDuration(blackboxTime)}`}
            tooltip="We always generate some inputs from scratch, and estimate this from how rarely those still find new branches"
          />{" "}
          to cover as many branches without coverage guidance.
        </>
      ) : coversMore ? (
        <>
          <div className="fuzzing-advantage__headline">
            It’s too early to tell how much fuzzing helps.
          </div>
          {fuzzed} That covered more branches than our inputs without coverage guidance,
          but we don’t yet know how long those would take to catch up.
        </>
      ) : (
        <>
          <div className="fuzzing-advantage__headline">Fuzzing isn’t ahead yet.</div>
          {fuzzed} We’ve covered as many branches without coverage guidance. Fuzzing
          helps most with branches that are hard to reach, and over longer runs.
        </>
      )}
    </div>
  )
}
