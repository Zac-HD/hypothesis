# Fuzzing benchmark from the Hypothesis Corpus (scratch)

Work in progress: a benchmark of real-world Hypothesis tests for comparing
fuzzing and input-generation strategies, with an owner-level train/test split.
Source data is the [Hypothesis Corpus 2026](https://huggingface.co/datasets/HypothesisWorks/Hypothesis-Corpus-2026).

## Layout

- `selection/` picks the tests and splits them.
  - `coverage_growth.py data_test_cases.db growth.csv` scans every recorded test
    case and writes a per-test coverage-growth table.
  - `candidates.py data.db growth.csv candidates.json` applies the filters:
    5-90% of runtime in generation, a new non-test line at case 10 or later,
    at least one star, at most 200 surviving tests per owner, and no copied or
    vendored tests.
  - `split.py data.db growth.csv candidates.json benchmark_split.csv` assigns
    whole owners to train or test, stratified by size, failures and stars.
- `data/benchmark_split.csv.gz` is the manifest: one row per test.
- `data/groups.json.gz` packs the repos into containers of about 100 tests, with
  pinned commits, pinned requirements and per-test weights. Both data files are
  gzipped only so that the repository's spell checker skips them.
- `harness/` builds and runs the containers.
- `results/` holds calibration output, once a run has finished.

## Running

Needs Docker, `uv`, and a Hypothesis wheel for Python 3.12. Put the `uv`
binary, the wheel, and a `ca.crt` (extra CA certificate; an empty file if you
need none) next to `harness/Dockerfile`, then:

    docker build -t bench-base harness
    gunzip -k data/benchmark_split.csv.gz
    python harness/make_groups.py data/benchmark_split.csv data.db data/groups.json && gzip -n data/groups.json
    harness/build_group.sh test-03       # network on, no credentials
    harness/run_group.sh test-03 0       # seed 0, network off
    python harness/summarize.py harness/work 0

`harness/pipeline.sh` does build, two seeds, and image cleanup for every group.

Building executes arbitrary code from the benchmark repos, so it only ever
happens inside a container. Each test runs in its own process with 500
examples, a 300 second timeout, and `harness/benchplugin.py` forcing uniform
settings and recording a coverage curve.

## Scoring

Every test is run, and each carries `weight = min(1, 10 / owner's test count)`
so that no owner counts for more than ten tests.

## Known gaps

- The corpus pinned requirements on Linux ARM; some pins do not install on x86.
- Only a 500-example calibration has been run, not a timed fuzzing comparison.
- `ObservabilityConfig` and observation objects are internal Hypothesis API.

## Calibration results

`results/` holds one 500-example, generate-only run of every test for each of
two seeds, packed by `harness/collect_results.py`, plus the per-repo build
status. `harness/calibration.py data/groups.json.gz results` prints the summary
and writes `results/calibration.csv.gz` with a verdict per test. A test is
`usable` if it passed on both seeds.

| split | tests | usable | failed | flaky | setup-failed | timeout | error | skipped |
|-------|-------|--------|--------|-------|--------------|---------|-------|---------|
| train | 698   | 634    | 20     | 13    | 21           | 6       | 4     | 0       |
| test  | 680   | 644    | 23     | 6     | 2            | 2       | 1     | 2       |

Usable tests cover 109 train and 115 test repos (101 and 106 owners), and keep
360 of 417 and 368 of 400 units of owner-capped weight. Four repos could no
longer be fetched at their pinned commit, which accounts for 20 of the
setup failures.
