# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Fuzz each test with two versions of Hypothesis, and compare what they covered."""

import argparse
import hashlib
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from compare import load_runs, report
from measure import measure
from record import BenchmarkError, collect, record

TARGETS = Path(__file__).parent / "targets"


def schedule(nodeids, *, repetitions):
    """Every run to make, in an order which spreads any drift in how fast this
    machine is evenly between versions."""
    rng = random.Random(0)
    jobs = []
    for repetition in range(repetitions):
        for nodeid in rng.sample(nodeids, len(nodeids)):
            for label in rng.sample(["old", "new"], 2):
                jobs.append((nodeid, label, repetition))
    return jobs


def run_path(directory, nodeid, label, repetition):
    digest = hashlib.sha256(nodeid.encode()).hexdigest()[:16]
    return directory / "runs" / f"{digest}-{label}-{repetition}.json"


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "targets", nargs="*", help="pytest arguments; defaults to our own targets"
    )
    parser.add_argument("--old", required=True, help="python with the old version")
    parser.add_argument("--new", required=True, help="python with the new version")
    parser.add_argument("--seconds", type=float, default=60, help="per run")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument(
        "--jobs",
        type=int,
        default=max((os.cpu_count() or 1) // 2, 1),
        help="how many runs to make at once; more than one per core is noisy",
    )
    parser.add_argument(
        "--source",
        action="append",
        help="count branches in this directory; defaults to pytest's rootdir",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            ".hypothesis", "fuzz-benchmark", f"{datetime.now():%Y%m%d-%H%M%S}"
        ),
        help="directory to save results in, or to resume from",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    pythons = {"old": args.old, "new": args.new}
    targets = args.targets or [str(TARGETS)]
    cwd = os.getcwd() if args.targets else TARGETS
    rootdir, nodeids = collect(args.new, targets, cwd=cwd)
    if not nodeids:
        sys.exit("Didn't collect any Hypothesis tests")
    sources = [str(Path(p).resolve()) for p in args.source or [rootdir]]

    # We can resume, but only with results that mean the same thing.
    config = {"seconds": args.seconds, "sources": sources, **pythons}
    config_path = args.output / "config.json"
    (args.output / "runs").mkdir(parents=True, exist_ok=True)
    if not config_path.exists():
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    elif json.loads(config_path.read_text(encoding="utf-8")) != config:
        sys.exit(f"{args.output} has results from a different configuration")

    def go(job):
        nodeid, label, repetition = job
        path = run_path(args.output, *job)
        if path.exists():
            return True
        python = pythons[label]
        try:
            run = record(python, nodeid, seconds=args.seconds, cwd=rootdir)
            corpus = run.pop("corpus")
            branches = measure(python, nodeid, corpus, sources=sources, cwd=rootdir)
        except BenchmarkError as e:
            print(f"{nodeid} ({label}, #{repetition}): {e}", flush=True)
            return False
        run |= {"nodeid": nodeid, "label": label, "branches": branches}
        partial = path.with_suffix(".partial")
        partial.write_text(json.dumps(run), encoding="utf-8")
        partial.replace(path)
        print(
            f"{nodeid} ({label}, #{repetition}): {len(branches)} branches", flush=True
        )
        return True

    jobs = schedule(nodeids, repetitions=args.repetitions)
    with ThreadPoolExecutor(args.jobs) as executor:
        failed = list(executor.map(go, jobs)).count(False)
    print(f"\nResults are in {args.output}\n")
    print(report(load_runs(args.output)))
    if failed:
        sys.exit(f"\n{failed} of {len(jobs)} runs failed; see above for why")


if __name__ == "__main__":
    main()
