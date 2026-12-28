# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Compare how much of the code under test two versions of HypoFuzz covered."""

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path


def load_runs(directory):
    """Every recorded run, as ``{nodeid: {"old": [run, ...], "new": [run, ...]}}``."""
    tests = defaultdict(lambda: {"old": [], "new": []})
    for path in sorted(Path(directory, "runs").glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        tests[run["nodeid"]][run["label"]].append(run)
    return dict(tests)


def coverage(run, at):
    return sum(when <= at for when in run["branches"].values())


def _logs(runs, at):
    return [math.log(max(coverage(run, at), 1)) for run in runs]


def bootstrap_interval(effects, *, resamples=10_000):
    """A 95% percentile interval for the mean of ``effects``, over tests."""
    rng = random.Random(0)
    means = sorted(
        statistics.fmean(rng.choices(effects, k=len(effects))) for _ in range(resamples)
    )
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def is_saturated(test):
    """Whether every run of both versions ended up with the same branches."""
    return len({frozenset(run["branches"]) for run in test["old"] + test["new"]}) == 1


def compare(tests, *, at):
    """Compare versions after ``at`` seconds, with equal weight for each test."""
    effects = []
    variances = []
    for test in tests.values():
        old, new = _logs(test["old"], at), _logs(test["new"], at)
        effects.append(statistics.fmean(new) - statistics.fmean(old))
        variances += [statistics.variance(x) for x in (old, new) if len(x) > 1]
    ties = sum(math.isclose(e, 0, abs_tol=1e-9) for e in effects)
    wins = sum(e > 1e-9 for e in effects)
    low, high = bootstrap_interval(effects)
    return {
        "ratio": math.exp(statistics.fmean(effects)),
        "interval": (math.exp(low), math.exp(high)),
        "median": math.exp(statistics.median(effects)),
        "wins": wins,
        "losses": len(effects) - wins - ties,
        "ties": ties,
        "spread": (
            math.exp(math.sqrt(statistics.fmean(variances))) - 1 if variances else None
        ),
    }


def report(tests):
    """Describe the comparison between the two versions, as text."""
    paired = {k: v for k, v in tests.items() if v["old"] and v["new"]}
    lines = []
    if missing := len(tests) - len(paired):
        lines.append(f"Ignoring {missing} tests without a run of each version.")
    if not paired:
        return "\n".join([*lines, "There is nothing to compare."])

    seconds = min(r["seconds"] for t in paired.values() for r in t["old"] + t["new"])
    lines += [f"Branches covered after {seconds:g}s, for each repetition:", ""]
    width = max(map(len, paired))
    for nodeid, test in paired.items():
        counts = [
            "/".join(str(coverage(run, seconds)) for run in test[label])
            for label in ("old", "new")
        ]
        lines.append(f"  {nodeid:<{width}}  {counts[0]:>15} -> {counts[1]}")

    lines += [
        "",
        f"New / old, as a geometric mean over {len(paired)} tests:",
        "",
        "  seconds  ratio  95% interval   median  win/loss/tie  spread of repeats",
    ]
    for at in (seconds / 4, seconds / 2, seconds):
        result = compare(paired, at=at)
        low, high = result["interval"]
        record = f"{result['wins']}/{result['losses']}/{result['ties']}"
        spread = "?" if result["spread"] is None else f"{result['spread']:.1%}"
        lines.append(
            f"  {at:7g}  {result['ratio']:.3f}  {low:.3f} - {high:.3f}  "
            f"{result['median']:.3f}  {record:>12}  {spread:>17}"
        )
    lines += [
        "",
        "The last row is the result; the others show how we got there. The spread is",
        "the standard deviation between repeats of one test with the same version.",
    ]
    if saturated := sum(map(is_saturated, paired.values())):
        lines.append(
            f"In {saturated} of {len(paired)} tests, every run covered the same branches "
            "by the end. A tie at the\nceiling tells us nothing about which version is "
            "better, and pulls the ratio towards 1."
        )
    if failed := sum(
        any(run["failed_at"] is not None for run in test["old"] + test["new"])
        for test in paired.values()
    ):
        lines.append(
            f"{failed} tests failed in some run. We stop fuzzing a test once it fails, "
            "so finding a bug\nsooner looks like covering less."
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="where run.py saved its results")
    print(report(load_runs(parser.parse_args().directory)))
