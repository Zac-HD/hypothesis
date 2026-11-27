# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import json
import re
import sys
import sysconfig
from collections import defaultdict
from pathlib import Path

import pytest

from hypothesis import Phase, given, note, settings, strategies as st
from hypothesis.internal import scrutineer
from hypothesis.internal.compat import PYPY
from hypothesis.internal.scrutineer import (
    EXPLANATION_STUB,
    explanatory_lines,
    get_explaining_locations,
    make_report,
)
from hypothesis.vendor import pretty

from tests.common.utils import skipif_threading

# We skip tracing for explanations under PyPy, where it has a large performance
# impact, or if there is already a trace function (e.g. coverage or a debugger)
pytestmark = pytest.mark.skipif(PYPY or sys.gettrace(), reason="See comment")

BUG_MARKER = "# BUG"
DEADLINE_PRELUDE = """
from datetime import timedelta
from hypothesis.errors import DeadlineExceeded
"""
PRELUDE = """
from hypothesis import Phase, given, settings, strategies as st

@settings(phases=tuple(Phase), derandomize=True)
"""
TRIVIAL = """
@given(st.integers())
def test_reports_branch_in_test(x):
    if x > 10:
        raise AssertionError  # BUG
"""
MULTIPLE_BUGS = """
@given(st.integers(), st.integers())
def test_reports_branch_in_test(x, y):
    if x > 10:
        raise (AssertionError if x % 2 else Exception)  # BUG
"""
LOOP = """
@given(st.lists(st.integers()))
def test_reports_branch_in_loop(xs):
    total = 0
    for x in xs:
        if x > 10:
            raise AssertionError  # BUG
        total += x
"""
EXCEPT = """
@given(st.integers())
def test_reports_exception_handler(x):
    try:
        1 // max(10 - x, 0)
    except ZeroDivisionError:  # BUG
        x += 1
        raise AssertionError
"""
DISPATCH = """
@given(st.integers())
def test_reports_function_only_called_when_failing(x):
    (fail if x > 10 else abs)(x)

def fail(x):
    raise AssertionError  # BUG
"""
DOWNSTREAM = """
@given(st.integers())
def test_reports_only_the_first_line(x):
    if x > 10:
        y = helper(x)  # BUG
        raise AssertionError

def helper(x):
    for _ in range(3):
        if x:
            x += 1
    return x
"""
FRAGMENTS = (
    pytest.param(TRIVIAL, id="trivial"),
    pytest.param(MULTIPLE_BUGS, id="multiple-bugs"),
    pytest.param(LOOP, id="loop"),
    pytest.param(EXCEPT, id="except"),
    pytest.param(DISPATCH, id="dispatch"),
    pytest.param(DOWNSTREAM, id="downstream"),
)


def get_reports(file_contents, *, testdir):
    # Takes the source code string with "# BUG" comments, and returns a list of
    # multi-line report strings which we expect to see in explain-mode output.
    # The list length is the number of explainable bugs, usually one.
    test_file = str(testdir.makepyfile(file_contents))
    pytest_stdout = str(testdir.runpytest_inprocess(test_file, "--tb=native").stdout)

    # mypyc-compiled black/blib2to3 caches module references at the C level,
    # which can desync from sys.modules after pytester's
    # SysModulesSnapshot.restore() evicts blib2to3.pygram. The next
    # `from . import pygram` then raises KeyError (newer mypyc) or
    # AttributeError (older mypyc).
    upstream_crashes = (
        "AttributeError: module 'blib2to3.pygram' has no attribute 'python_symbols'",
        "KeyError: 'blib2to3.pygram'",
    )
    if any(c in pytest_stdout for c in upstream_crashes):
        pytest.xfail(reason="upstream error in Black/mypyc")

    explanations = {
        i: {(test_file, i)}
        for i, line in enumerate(file_contents.splitlines())
        if line.endswith(BUG_MARKER)
    }
    expected = [
        ("\n".join(r), "\n    | ".join(r))  # single, ExceptionGroup
        for r in make_report(explanations).values()
    ]
    return pytest_stdout, expected


@skipif_threading  # runpytest_inprocess is not thread safe
@pytest.mark.parametrize("code", FRAGMENTS)
def test_explanations(code, testdir):
    pytest_stdout, expected = get_reports(PRELUDE + code, testdir=testdir)
    assert len(expected) == code.count(BUG_MARKER)
    for single, group in expected:
        assert single in pytest_stdout or group in pytest_stdout
    # and we don't report anything else, e.g. lines downstream of the bug
    reported = re.findall(r"^[ |E]*[^ ]+\.py:\d+$", pytest_stdout, flags=re.MULTILINE)
    assert len(reported) == len(expected)


@skipif_threading  # runpytest_inprocess is not thread safe
@pytest.mark.parametrize("code", FRAGMENTS)
def test_no_explanations_if_deadline_exceeded(code, testdir):
    code = code.replace("AssertionError", "DeadlineExceeded(timedelta(), timedelta())")
    pytest_stdout, _ = get_reports(DEADLINE_PRELUDE + PRELUDE + code, testdir=testdir)
    assert "Explanation:" not in pytest_stdout


NO_SHOW_CONTEXTLIB = """
from contextlib import contextmanager
from hypothesis import given, strategies as st, Phase, settings

@contextmanager
def ctx():
    yield

@settings(phases=list(Phase))
@given(st.integers())
def test(x):
    with ctx():
        assert x < 100
"""


@skipif_threading  # runpytest_inprocess is not thread safe
@pytest.mark.skipif(PYPY, reason="Tracing is slow under PyPy")
def test_skips_uninformative_locations(testdir):
    pytest_stdout, _ = get_reports(NO_SHOW_CONTEXTLIB, testdir=testdir)
    assert "Explanation:" not in pytest_stdout


@given(st.randoms())
@settings(max_examples=5)
def test_report_sort(random):
    # show local files first, then site-packages, then stdlib

    lines = [
        # local
        (__file__, 10),
        # site-packages
        (pytest.__file__, 123),
        (pytest.__file__, 124),
        # stdlib
        (json.__file__, 43),
        (json.__file__, 42),
    ]
    random.shuffle(lines)
    explanations = {"origin": lines}
    report = make_report(explanations)
    report_lines = report["origin"][2:]
    report_lines = [line.strip() for line in report_lines]

    expected_lines = [
        f"{__file__}:10",
        f"{pytest.__file__}:123",
        f"{pytest.__file__}:124",
        f"{json.__file__}:42",
        f"{json.__file__}:43",
    ]

    note(f"sysconfig.get_paths(): {pretty.pretty(sysconfig.get_paths())}")
    note(f"actual lines: {pretty.pretty(report_lines)}")
    note(f"expected lines: {pretty.pretty(expected_lines)}")

    assert report_lines == expected_lines


def branchy(xs):
    for x in xs:
        if x:
            y = 1
        else:
            y = 2
    return y


def test_tracer_reports_each_way_to_reach_a_line():
    with scrutineer.Tracer(should_trace=True) as tracer:
        branchy([0, 1, 0, 1])
    start = branchy.__code__.co_firstlineno
    branches = {
        (src[1] - start, dst[1] - start)
        for src, dst in tracer.branches
        if src is not None and src[0] == dst[0] == __file__
    }
    lines = {dst for _, dst in branches}
    assert lines == {1, 2, 3, 5, 6}
    # including where we'd already been to both the source and destination
    assert {(1, 2), (2, 3), (2, 5), (1, 6)} <= branches


def test_zipimported_stdlib_counts_as_stdlib(monkeypatch):
    # Under Pyodide the stdlib is imported from e.g. "/lib/python314.zip".
    monkeypatch.setattr(sys, "path", [*sys.path, "/fake/python314.zip"])
    assert Path("/fake/python314.zip") in scrutineer._stdlib_dirs()


def test_explanations_drop_stdlib_locations():
    stdlib_loc = (json.__file__, 1)
    explanations = get_explaining_locations(
        {"origin": [frozenset([(None, stdlib_loc)])]}
    )
    assert explanations == {"origin": set()}

    # similar locations in user code are still reported
    local_loc = (__file__, 1)
    explanations = get_explaining_locations(
        {"origin": [frozenset([(None, local_loc)])]}
    )
    assert explanations == {"origin": {local_loc}}


def test_make_report_caps_long_explanations():
    # if there are more locations than fit under cap_lines_at, make_report
    # truncates them and reports how many were hidden.
    locations = {(f"/a/b{i}.py", i) for i in range(10)}
    report = make_report({"origin": locations}, cap_lines_at=2)
    lines = report["origin"]

    assert lines[: len(EXPLANATION_STUB)] == list(EXPLANATION_STUB)
    report_lines = lines[len(EXPLANATION_STUB) :]
    assert len(report_lines) == 3
    assert report_lines[-1] == "        (and 8 more with settings.verbosity >= verbose)"


def test_explanatory_lines_short_circuits_if_already_tracing(monkeypatch):
    # if a trace function is already active (eg via a debugger or coverage)
    # while the explain phase runs, we bail out early instead
    # of reporting a (probably-incomplete) explanation.
    monkeypatch.setattr(sys, "gettrace", lambda: lambda *args: None)
    result = explanatory_lines({}, settings(phases=tuple(Phase)))
    assert result == defaultdict(list)
