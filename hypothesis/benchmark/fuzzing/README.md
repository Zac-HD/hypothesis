# Benchmarking HypoFuzz

These tools compare how much of some code two versions of HypoFuzz can cover. Use them to
find out whether a change to the fuzzer is an improvement. They're too slow and too noisy
to be a check in CI, where we only test that the tools themselves work.

To compare a release to your last commit:

```
./build.sh benchmark-fuzz --old 6.173.3 --new HEAD --seconds 60
```

`--old` and `--new` can each be a release or a git revision, but not uncommitted changes.
Everything else is passed on to `run.py`; for a list of options see
`python hypothesis/benchmark/fuzzing/run.py --help`. If it's interrupted, pass the same
arguments and `--output` directory to resume. This needs Python 3.12 or later, and doesn't
support Windows.

## How it works

1. `record.py` fuzzes each test alone for a fixed time, not counting startup, and logs
   every input that HypoFuzz saves to its corpus. We interleave the versions, so that they
   share any drift in the speed of the machine.
2. `measure.py` replays those inputs, to find when each branch was first covered. We don't
   use HypoFuzz's own count of behaviors, because what it counts can differ between
   versions. Each corpus is replayed by the version which saved it, as the same choices
   might mean something else to another version, but they're all measured by the same
   tracer, and only for branches in the code under test.
3. `compare.py` compares the number of branches for each test, and reports the geometric
   mean of new / old with a bootstrap interval over tests. Run it on an `--output`
   directory to see the results again.

## Reading the results

- Run a version against itself (`--old HEAD --new HEAD`) to see how large a difference can
  come from chance alone.
- The interval is about tests like the ones you ran, and with fewer than ten or so it's
  likely to be too narrow. Adding tests helps more than adding repetitions: in a trial on
  tests from twelve open-source projects, the effect of changing version varied more
  between tests than between repetitions.
- Tests where every run covers the same branches say nothing about which version is better,
  and pull the ratio towards 1. Use a shorter `--seconds`, or harder tests.
- Choose `--seconds` and the tests before you look at any results.

## What to run it on

Our tests in `targets/` are small, so that anyone can run them, and depend only on the
standard library. They include slow and fast tests, parsers, stateful tests, branches which
take several steps to reach, and controls where versions should tie. They are enough to
notice a large change, but there are too few of them, and they're too artificial, to
estimate how much better HypoFuzz has got for real projects.

You can use other tests by passing pytest arguments, and the directory of the code which
they test:

```
python hypothesis/benchmark/fuzzing/run.py --old old/bin/python --new new/bin/python \
    --source src/mypackage tests/
```

where each Python has the project and one version of `hypothesis[fuzz]` installed. This runs
the project's code, so use a container if you don't trust it. HypoFuzz skips some tests,
such as those without a database, and stops at the first failure in each of the others.

## Simulating a campaign

Fuzzing each test alone says nothing about how HypoFuzz shares its time between tests.
`simulate.py` replays our recordings through its real scheduler, as if one worker had been
fuzzing all of the tests, and compares that to giving each test the same time:

```
new/bin/python hypothesis/benchmark/fuzzing/simulate.py <the --output directory>
```

Run it with a Python which has the version of `hypothesis[fuzz]` whose scheduler you want
to simulate, which must be recent enough to have `choose_option`. The runs from both
versions use that one scheduler, so this can't compare schedulers from two releases.

**Treat its results as hypotheses, to confirm by really fuzzing the tests together.** We
haven't checked this simulator against real fuzzing. We did check the prototype which it's
based on, for 13 tests from one environment:

- For an older scheduler, which chose tests by a softmax over their recent rates, the
  simulated share of time for each test was close to the real one, and far closer than
  guessing that each test got an equal share.
- For the current scheduler it was no better than that guess, and it overpredicted the
  number of inputs by about 12%.

It leaves out other workers and the cost of replaying a saved corpus, assumes a fixed cost
to switch tests, and knows only what is in HypoFuzz's reports, so the evidence that it gives
the scheduler is an approximation. It assumes that nothing more is found after the end of a
recording, and tells you how much of the time was extrapolated like that. Use a shorter
`--budget`, or record for longer, if that's more than a few percent.
