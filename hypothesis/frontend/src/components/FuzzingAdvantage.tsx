import { faCircleInfo } from "@fortawesome/free-solid-svg-icons"
import { FontAwesomeIcon } from "@fortawesome/react-fontawesome"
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
        Random inputs alone would take at least {formatRoughly(ratio)}× as long to find
        similar coverage.{" "}
        <a
          href="https://hypothesis.readthedocs.io/en/latest/hypofuzz/features.html#coverage-from-random-inputs"
          target="_blank"
          className="tooltip fuzzing-advantage__info"
          aria-label="How we estimate this"
        >
          <FontAwesomeIcon icon={faCircleInfo} />
          <span className="tooltip__text">
            We always generate some inputs at random, and estimate this from how rarely
            those cover each branch. Click for details.
          </span>
        </a>
      </div>
      Fuzzing took {formatDuration(fuzzingTime)}
      {ntests > 1 && ` across ${ntests.toLocaleString()} tests`} to cover this many
      branches. We’re 95% confident that random inputs would take at least{" "}
      {formatDuration(blackboxTime)} on average.
    </div>
  )
}
