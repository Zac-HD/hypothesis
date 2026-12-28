# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Simulate one HypoFuzz worker sharing its time between all of the recorded tests.

This uses HypoFuzz's real scheduler, but takes what it learns about each test from
our recordings of fuzzing that test alone. See the README for how far to trust it.
"""

import argparse
import math
import statistics
from bisect import bisect_right
from pathlib import Path
from random import Random

from compare import coverage, load_runs

from hypothesis.extra.hypofuzz.bayes import (
    BehaviorRate,
    FirstLookPrior,
    Option,
    choose_option,
)
from hypothesis.extra.hypofuzz.hypofuzz import MIN_COMMITMENT


class Recording:
    """What HypoFuzz knew about a test, after each second of fuzzing it."""

    def __init__(self, run):
        self.run = run
        self.seconds = run["seconds"]
        # we can't fuzz a test for any longer once it has failed
        self.limit = math.inf if run["failed_at"] is None else run["failed_at"]
        points = [(0.0, 0.0, 0)]
        inputs = 0
        for report in run["reports"]:
            points.append((report["at"], report["elapsed_time"], report["behaviors"]))
            inputs = max(inputs, report["inputs"])
        self.at, self.elapsed, self.behaviors = zip(*points, strict=True)
        end = self.at[-1]
        self.pace = self.elapsed[-1] / end if end else 1.0
        self.seconds_per_input = end / inputs if inputs else self.seconds

    def evidence(self, seconds):
        """How many behaviors we'd found after this long, and in how much time
        by HypoFuzz's own clock, which leaves out some of its overhead."""
        i = bisect_right(self.at, seconds) - 1
        elapsed = self.elapsed[i]
        if i + 1 < len(self.at):
            fraction = (seconds - self.at[i]) / (self.at[i + 1] - self.at[i])
            elapsed += fraction * (self.elapsed[i + 1] - elapsed)
        else:
            elapsed += (seconds - self.at[i]) * self.pace
        return self.behaviors[i], elapsed


def equal_time(recordings, *, budget):
    """Give the same time to each test, or less only if it would have failed."""
    spent = [0.0] * len(recordings)
    order = sorted(range(len(recordings)), key=lambda i: recordings[i].limit)
    for done, i in enumerate(order):
        share = (budget - sum(spent)) / (len(order) - done)
        spent[i] = min(share, recordings[i].limit)
    return spent


def hypofuzz_time(recordings, *, budget, switch_cost, random):
    """How many seconds HypoFuzz's scheduler would give to each test."""
    spent = [0.0] * len(recordings)
    rates = [BehaviorRate() for _ in recordings]
    prior = FirstLookPrior()
    current = None
    clock = 0.0
    while clock < budget:
        valid = [i for i, r in enumerate(recordings) if spent[i] < r.limit]
        if not valid:
            break
        options = []
        for i in valid:
            pooled = BehaviorRate(prior_seconds=prior.seconds_per_behavior)
            pooled.extend(rates[i])
            options.append(Option(pooled))
        index, horizon = choose_option(
            options,
            current=valid.index(current) if current in valid else None,
            switch_cost=switch_cost,
            min_commitment=MIN_COMMITMENT,
            random=random,
        )
        chosen = valid[index]
        if chosen != current:
            clock += switch_cost
            horizon -= switch_cost
            current = chosen

        recording = recordings[chosen]
        # we only stop between inputs
        per_input = recording.seconds_per_input
        seconds = math.ceil(horizon / per_input) * per_input
        seconds = min(seconds, recording.limit - spent[chosen])
        seconds = max(min(seconds, budget - clock), 0.0)
        clock += seconds
        spent[chosen] += seconds

        first_look = not rates[chosen].total_seconds
        rates[chosen].observe(*recording.evidence(spent[chosen]))
        if first_look:
            prior.update(
                behaviors=rates[chosen].total_behaviors,
                seconds=rates[chosen].total_seconds,
            )
    return spent


def simulate(tests, *, budget, switch_cost, samples):
    """Results for each version and scheduler, from ``samples`` campaigns which
    each use one of our recordings of each test, chosen at random."""
    best = {
        nodeid: max(len(run["branches"]) for run in test["old"] + test["new"])
        for nodeid, test in tests.items()
    }
    recordings = {
        label: {n: [Recording(run) for run in test[label]] for n, test in tests.items()}
        for label in ("old", "new")
    }
    results = {}
    for label, by_test in recordings.items():
        for scheduler in ("hypofuzz", "equal"):
            scores = []
            extrapolated = total = 0.0
            for seed in range(samples):
                random = Random(seed)
                chosen = [random.choice(options) for options in by_test.values()]
                if scheduler == "equal":
                    spent = equal_time(chosen, budget=budget)
                else:
                    spent = hypofuzz_time(
                        chosen, budget=budget, switch_cost=switch_cost, random=random
                    )
                scores.append(
                    statistics.fmean(
                        coverage(r.run, seconds) / max(best[nodeid], 1)
                        for nodeid, r, seconds in zip(best, chosen, spent, strict=True)
                    )
                )
                total += sum(spent)
                extrapolated += sum(
                    max(seconds - r.seconds, 0.0)
                    for r, seconds in zip(chosen, spent, strict=True)
                )
            results[label, scheduler] = {
                "score": statistics.fmean(scores),
                "deviation": statistics.pstdev(scores),
                "extrapolated": extrapolated / total,
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="where run.py saved its results")
    parser.add_argument(
        "--budget",
        type=float,
        help="length of the campaign in seconds; defaults to half of what we recorded",
    )
    parser.add_argument("--switch-cost", type=float, default=0.001, help="in seconds")
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()

    tests = {
        k: v for k, v in load_runs(args.directory).items() if v["old"] and v["new"]
    }
    if not tests:
        parser.error("no tests with a run of each version")
    recorded = [run["seconds"] for t in tests.values() for run in t["old"] + t["new"]]
    budget = args.budget or len(tests) * min(recorded) / 2
    results = simulate(
        tests, budget=budget, switch_cost=args.switch_cost, samples=args.samples
    )
    print(f"One worker, fuzzing {len(tests)} tests for {budget:g}s in total:\n")
    print("  runs  scheduler  score  deviation  extrapolated")
    for (label, scheduler), result in results.items():
        print(
            f"  {label:4}  {scheduler:9}  {result['score']:.3f}  "
            f"{result['deviation']:9.3f}  {result['extrapolated']:12.1%}"
        )
    print(
        "\nThe score is the share of the most branches that any one run covered, as a\n"
        "mean over tests. We assume that nothing more is found in time extrapolated past\n"
        "the end of a recording, so distrust any row with much of it.\n"
        "Both versions' runs use the scheduler from the installed Hypothesis."
    )


if __name__ == "__main__":
    main()
