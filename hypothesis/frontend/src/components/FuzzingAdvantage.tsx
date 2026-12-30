import { Tooltip } from "src/components/Tooltip"
import { Test } from "src/types/test"
import { formatDuration, formatRoughly, fuzzingAdvantage } from "src/utils/blackbox"

// we only show this once we're confident that fuzzing is at least this much better
const MIN_RATIO = 2
const MIN_SECONDS = 1

export function FuzzingAdvantage({ tests }: { tests: Test[] }) {
  const advantage = fuzzingAdvantage(tests)
  if (advantage === null) {
    return null
  }

  const { ntests, fuzzingTime, blackboxTime } = advantage
  const ratio = blackboxTime / fuzzingTime
  // and the times are only meaningful once they add up to something
  if (ratio < MIN_RATIO || blackboxTime < MIN_SECONDS) {
    return null
  }

  return (
    <div className="card fuzzing-advantage">
      <div className="fuzzing-advantage__headline">
        Without coverage guidance, it would take at least {formatRoughly(ratio)}× as
        long to cover as many branches.
      </div>
      Fuzzing took {formatDuration(fuzzingTime)}
      {ntests > 1 && ` across ${ntests.toLocaleString()} tests`}. We’d expect generating
      every input from scratch to take{" "}
      <Tooltip
        content={`at least ${formatDuration(blackboxTime)}`}
        tooltip="With 95% confidence for each test, going by how rarely the inputs that we do generate from scratch cover each branch"
      />
      .
    </div>
  )
}
