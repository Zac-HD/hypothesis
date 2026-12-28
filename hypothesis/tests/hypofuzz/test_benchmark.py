# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for the tools in hypothesis/benchmark/fuzzing"""

import base64
import json
import subprocess
import sys
from pathlib import Path
from random import Random

import pytest

from hypothesis.database import choices_to_bytes

BENCHMARK = Path(__file__).parents[2] / "benchmark" / "fuzzing"
sys.path.append(str(BENCHMARK))

import compare  # noqa: E402
from measure import measure  # noqa: E402
from record import BenchmarkError, collect, parse_log, record  # noqa: E402
from simulate import Recording, equal_time, hypofuzz_time, simulate  # noqa: E402

needs_monitoring = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="uses sys.monitoring"
)


def new_run(*found_at, seconds=60, failed_at=None, prefix=""):
    return {
        "seconds": seconds,
        "failed_at": failed_at,
        "branches": {f"{prefix}{i}": at for i, at in enumerate(found_at)},
    }


def new_test(*, old, new):
    return {
        "old": [new_run(*[1] * n) for n in old],
        "new": [new_run(*[1] * n) for n in new],
    }


def test_compares_with_equal_weight_for_each_test():
    tests = {
        "doubled": new_test(old=[100, 100], new=[200, 200]),
        "halved": new_test(old=[2, 2], new=[1, 1]),
        "tied": new_test(old=[5, 5], new=[5, 5]),
    }
    result = compare.compare(tests, at=60)
    assert result["ratio"] == pytest.approx(1)
    assert result["median"] == pytest.approx(1)
    assert result["interval"] == (pytest.approx(0.5), pytest.approx(2))
    assert (result["wins"], result["losses"], result["ties"]) == (1, 1, 1)
    assert result["spread"] == 0


def test_spread_is_between_repeats_of_the_same_version():
    result = compare.compare({"a": new_test(old=[10], new=[20])}, at=60)
    assert result["spread"] is None
    result = compare.compare({"a": new_test(old=[10, 20], new=[10, 20])}, at=60)
    assert result["ratio"] == 1
    assert result["spread"] == pytest.approx(2**0.5**0.5 - 1)


def test_only_counts_what_was_covered_in_time():
    run = new_run(1, 10, 50)
    assert [compare.coverage(run, at) for at in (0, 1, 30, 60)] == [0, 1, 2, 3]


def test_is_saturated():
    assert compare.is_saturated({"old": [new_run(1, 2)], "new": [new_run(30, 40)]})
    # as many branches, but not the same ones
    assert not compare.is_saturated(
        {"old": [new_run(1, 2)], "new": [new_run(1, 2, prefix="other")]}
    )


def test_report_explains_what_not_to_conclude():
    tests = {
        "tied": new_test(old=[5], new=[5]),
        "failed": {"old": [new_run(1)], "new": [new_run(1, 1, failed_at=3)]},
        "unpaired": {"old": [new_run(1)], "new": []},
    }
    report = compare.report(tests)
    assert "Ignoring 1 tests" in report
    assert "In 1 of 2 tests, every run covered the same branches" in report
    assert "1 tests failed in some run" in report
    assert "nothing to compare" in compare.report({})


def test_parses_log():
    def report(timestamp, n):
        value = {
            "timestamp": timestamp,
            "elapsed_time": n / 10,
            "behaviors": n,
            "status_counts": {"0": 1, "2": n},
        }
        return base64.b64encode(json.dumps(value).encode()).decode()

    run = parse_log(
        [
            [101, "corpus", "first"],
            [100, "other", None],
            [103, "failure", None],
            [102, "report", report(101.5, 3)],
            [104, "failure", None],
            [106, "corpus", "too late"],
            [106, "report", report(106, 9)],
        ],
        seconds=5,
    )
    assert run == {
        "seconds": 5,
        "failed_at": 3,
        "corpus": [[1, "first"]],
        "reports": [{"at": 1.5, "elapsed_time": 0.3, "behaviors": 3, "inputs": 4}],
    }


EXAMPLE = """
from hypothesis import given, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, rule

@given(st.integers())
def test_integers(n):
    if n == 1:
        n += 1
    elif n == 2:
        n += 2

class Machine(RuleBasedStateMachine):
    @rule(n=st.integers())
    def step(self, n):
        if n > 0:
            n += 1

TestMachine = Machine.TestCase

def test_is_not_property_based():
    pass
"""


@pytest.fixture
def example(tmp_path):
    tmp_path.joinpath("test_example.py").write_text(EXAMPLE, encoding="utf-8")
    tmp_path.joinpath("pytest.ini").write_text("[pytest]", encoding="utf-8")
    return tmp_path


def test_collects_property_based_tests(example):
    assert collect(sys.executable, ["."], cwd=example) == (
        str(example),
        ["test_example.py::test_integers", "test_example.py::TestMachine::runTest"],
    )


@needs_monitoring
def test_measures_when_each_branch_was_first_covered(example):
    corpus = [
        [at, base64.b64encode(choices_to_bytes([n])).decode()]
        for at, n in [(1, 0), (2, 1), (3, 1), (4, 2), (5, 3)]
    ]
    branches = measure(
        sys.executable,
        "test_example.py::test_integers",
        corpus,
        sources=[example],
        cwd=example,
    )
    # each `if` first goes one way, and then the other
    assert sorted(branches.values()) == [1, 1, 2, 4]
    assert all(b.startswith("test_example.py:5:test_integers:") for b in branches)

    assert not measure(
        sys.executable,
        "test_example.py::test_integers",
        corpus,
        sources=[example / "elsewhere"],
        cwd=example,
    )


@needs_monitoring
@pytest.mark.parametrize("test", ["test_integers", "TestMachine::runTest"])
def test_records_what_the_fuzzer_finds(example, test):
    nodeid = f"test_example.py::{test}"
    run = record(sys.executable, nodeid, seconds=2, cwd=example)
    assert run["failed_at"] is None
    assert run["reports"][-1]["inputs"] > 0
    branches = measure(
        sys.executable, nodeid, run["corpus"], sources=[example], cwd=example
    )
    assert branches
    assert all(0 <= at <= 2 for at in branches.values())


def test_explains_why_it_could_not_record(example):
    with pytest.raises(BenchmarkError, match="never started fuzzing"):
        nodeid = "test_example.py::test_is_not_property_based"
        record(sys.executable, nodeid, seconds=1, cwd=example)


def test_our_targets_pass():
    subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "."],
        cwd=BENCHMARK / "targets",
        check=True,
    )


def recorded_run(*found_at, seconds=100, failed_at=None):
    """A run which made ten inputs each second, and spent half of its time
    fuzzing by HypoFuzz's own clock."""
    end = seconds if failed_at is None else failed_at
    return new_run(*found_at, seconds=seconds, failed_at=failed_at) | {
        "reports": [
            {
                "at": at,
                "elapsed_time": at / 2,
                "behaviors": sum(t <= at for t in found_at),
                "inputs": 10 * at,
            }
            for at in sorted({*found_at, end})
        ]
    }


def test_recording_interpolates_and_extrapolates():
    recording = Recording(recorded_run(10, 50))
    assert recording.seconds_per_input == 0.1
    assert recording.evidence(0) == (0, 0)
    assert recording.evidence(30) == (1, 15)
    assert recording.evidence(50) == (2, 25)
    assert recording.evidence(200) == (2, 100)


def test_equal_time_reuses_what_a_failing_test_leaves():
    recordings = [
        Recording(recorded_run(1)),
        Recording(recorded_run(1, failed_at=10)),
        Recording(recorded_run(1)),
    ]
    assert equal_time(recordings, budget=30) == [10, 10, 10]
    assert equal_time(recordings, budget=90) == [40, 10, 40]


def test_simulates_the_real_scheduler():
    recordings = [
        Recording(recorded_run(*range(1, 100))),
        Recording(recorded_run(1)),
        Recording(recorded_run(1, failed_at=2)),
    ]
    spent = hypofuzz_time(recordings, budget=90, switch_cost=0.01, random=Random(0))
    # we lose a little to switching
    assert 85 < sum(spent) < 90
    assert spent[0] > 3 * spent[1]
    assert 0 < spent[2] <= 2
    assert spent == hypofuzz_time(
        recordings, budget=90, switch_cost=0.01, random=Random(0)
    )


def test_simulation_stops_if_every_test_has_failed():
    recordings = [Recording(recorded_run(1, failed_at=2))] * 2
    spent = hypofuzz_time(recordings, budget=90, switch_cost=0, random=Random(0))
    assert spent == [2, 2]


def test_simulation_reports_how_much_it_extrapolated():
    tests = {"a": {"old": [recorded_run(1, 80)], "new": [recorded_run(1, 2)]}}

    def result(budget):
        return simulate(tests, budget=budget, switch_cost=0, samples=3)

    short, long = result(50), result(200)
    for scheduler in ("hypofuzz", "equal"):
        assert short["old", scheduler]["score"] == 0.5
        assert short["new", scheduler]["score"] == 1
        assert short["old", scheduler]["extrapolated"] == 0
        assert long["old", scheduler]["score"] == 1
        assert long["old", scheduler]["extrapolated"] == pytest.approx(0.5)
