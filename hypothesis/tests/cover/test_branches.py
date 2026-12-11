# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import os
import sys
from types import SimpleNamespace

import pytest

from hypothesis import given, settings, strategies as st
from hypothesis.internal import branches
from hypothesis.internal.branches import Branch, BranchTracer, Location
from hypothesis.internal.observability import Coverage, ObservabilityConfig

needs_monitoring = pytest.mark.skipif(
    not branches.HAS_MONITORING, reason="needs sys.monitoring"
)


def source_to_trace(x):
    if x:
        return 1
    return 2


def loop(n):
    total = 0
    for i in range(n):
        if i % 2:
            total += i
    return total


def branch_offsets(code):
    """The (source, destination) offsets of each branch taken in code."""
    seen = []
    monitoring = sys.monitoring
    tool = monitoring.DEBUGGER_ID
    monitoring.use_tool_id(tool, "test")
    try:
        for event in branches._BRANCH_EVENTS:
            monitoring.register_callback(
                tool, event, lambda c, src, dst: seen.append((src, dst))
            )
        monitoring.set_local_events(tool, code, branches._LOCAL_EVENTS)
        source_to_trace(True)
        source_to_trace(False)
    finally:
        monitoring.set_local_events(tool, code, 0)
        monitoring.free_tool_id(tool)
    return seen


def within(collected, function):
    """The branches which are inside function, as our callbacks also hear about
    the branches of whichever test is calling them."""
    code = function.__code__
    lines = {line for _, _, line in code.co_lines() if line is not None}
    # copied, because iterating here is itself a branch which might be collected
    return {
        branch
        for branch in frozenset(collected)
        if branch.start.filename == code.co_filename and branch.start.line in lines
    }


def test_branches_are_interned():
    a = Branch.make(Location("f.py", 1, 2), Location("f.py", 3, 4))
    b = Branch.make(Location("f.py", 1, 2), Location("f.py", 3, 4))
    assert a is b
    assert str(a) == "f.py:1:2::3:4"
    other = Branch.make(Location("f.py", 1, 2), Location("g.py", 3, 4))
    assert str(other) == "f.py:1:2::g.py:3:4"


def test_should_trace():
    assert branches.should_trace(__file__)
    assert not branches.should_trace(branches.__file__)
    assert not branches.should_trace(os.__file__)
    assert not branches.should_trace(pytest.__file__)
    assert not branches.should_trace("<frozen posixpath>")
    assert branches.should_trace("/somewhere/else/user_code.py")
    # outside of a virtualenv, installed packages live inside the stdlib directory
    site_packages = branches.stdlib_path / "site-packages" / "user_code.py"
    assert branches.should_trace(str(site_packages))


@needs_monitoring
def test_collects_the_branches_of_each_use():
    tracer = BranchTracer()
    with tracer:
        source_to_trace(True)
    first = within(tracer.branches, source_to_trace)
    with tracer:
        source_to_trace(False)
    second = within(tracer.branches, source_to_trace)
    assert first
    assert second
    assert first.isdisjoint(second)


@needs_monitoring
def test_hot_branches_are_collected_again_by_the_next_use():
    tracer = BranchTracer()
    seen = []
    for _ in range(3):
        with tracer:
            loop(100)
        seen.append(within(tracer.branches, loop))
    assert len(seen[0]) >= 4
    assert seen[0] == seen[1] == seen[2]


@needs_monitoring
def test_inner_tracer_takes_over_until_it_exits():
    with BranchTracer() as outer:
        with BranchTracer() as inner:
            source_to_trace(True)
        source_to_trace(False)
    inner_branches = within(inner.branches, source_to_trace)
    outer_branches = within(outer.branches, source_to_trace)
    assert inner_branches
    assert outer_branches
    assert inner_branches.isdisjoint(outer_branches)


def test_disabled_tracer_collects_nothing():
    with BranchTracer(enabled=False) as tracer:
        source_to_trace(True)
    assert not tracer.branches


@needs_monitoring
def test_tracer_does_nothing_if_another_tool_has_our_id(monkeypatch):
    monkeypatch.setattr(branches, "_installed", False)
    monkeypatch.setattr(sys.monitoring, "get_tool", lambda tool_id: "another tool")
    with BranchTracer() as tracer:
        source_to_trace(True)
    assert not tracer.branches


def test_falls_back_to_tracing_lines_without_monitoring(monkeypatch):
    monkeypatch.setattr(branches, "HAS_MONITORING", False)
    previous = sys.gettrace()
    with BranchTracer() as tracer:
        source_to_trace(True)
    assert sys.gettrace() is previous
    # the line tracer may not be called at all, if coverage is measuring us
    assert all(branch.start.column is None for branch in within(tracer.branches, loop))


# sys.monitoring callbacks and trace functions are invisible to coverage, so we
# also call each of ours directly.


def test_line_tracer(monkeypatch):
    monkeypatch.setattr(branches, "should_trace", lambda fname: fname == "traced.py")
    tracer = BranchTracer()

    def frame(filename, lineno):
        return SimpleNamespace(
            f_code=SimpleNamespace(co_filename=filename), f_lineno=lineno
        )

    assert tracer._trace_lines(frame("other.py", 1), "call", None) is None
    trace = tracer._trace_lines
    assert tracer._trace_lines(frame("traced.py", 1), "call", None) == trace
    assert tracer._trace_lines(frame("traced.py", 1), "line", None) == trace
    assert tracer._trace_lines(frame("traced.py", 2), "line", None) == trace
    (branch,) = tracer.branches
    assert (branch.start.line, branch.end.line) == (1, 2)


@needs_monitoring
def test_py_start_enables_branch_events_only_where_we_trace(monkeypatch):
    assert branches._install()
    code = source_to_trace.__code__
    get = sys.monitoring.get_local_events
    sys.monitoring.set_local_events(branches.TOOL_ID, code, 0)
    monkeypatch.setattr(branches, "should_trace", lambda fname: False)
    assert branches._on_py_start(code, 0) is sys.monitoring.DISABLE
    assert get(branches.TOOL_ID, code) == 0
    # we leave them enabled, as they would be if we hadn't interfered
    monkeypatch.setattr(branches, "should_trace", lambda fname: True)
    assert branches._on_py_start(code, 0) is sys.monitoring.DISABLE
    assert get(branches.TOOL_ID, code) == branches._LOCAL_EVENTS


@needs_monitoring
@pytest.mark.parametrize(
    "callback", [branches._on_branch, branches._on_combined_branch]
)
def test_branch_callbacks_resolve_and_cache(monkeypatch, callback):
    code = source_to_trace.__code__
    offsets = sorted(set(branch_offsets(code)))
    assert offsets
    branches._BRANCHES_BY_OFFSET.pop(id(code), None)

    collecting = set()
    monkeypatch.setattr(branches, "_collecting", collecting)
    for source, destination in offsets:
        assert callback(code, source, destination) is None
    assert len(within(collecting, source_to_trace)) == len(offsets)

    # and again, now from the cache, into a new set
    again = set()
    monkeypatch.setattr(branches, "_collecting", again)
    for source, destination in offsets:
        assert callback(code, source, destination) is None
    assert within(again, source_to_trace) == within(collecting, source_to_trace)


@needs_monitoring
@pytest.mark.parametrize(
    "callback", [branches._on_branch, branches._on_combined_branch]
)
def test_branch_callbacks_disable_branches_without_positions(monkeypatch, callback):
    monkeypatch.setattr(branches, "_collecting", set())
    code = SimpleNamespace(
        co_filename="no_positions.py", co_positions=lambda: [(None,) * 4] * 2
    )
    assert callback(code, 0, 2) is sys.monitoring.DISABLE
    filenames = {b.start.filename for b in frozenset(branches._collecting)}
    assert "no_positions.py" not in filenames


@needs_monitoring
def test_branch_is_disabled_the_second_time_in_a_test_case(monkeypatch):
    code = source_to_trace.__code__
    source, destination = branch_offsets(code)[0]
    monkeypatch.setattr(branches, "_collecting", set())
    monkeypatch.setattr(branches, "_disabled_in", set())
    assert branches._on_branch(code, source, destination) is None
    assert code not in branches._disabled_in
    assert branches._on_branch(code, source, destination) is sys.monitoring.DISABLE
    assert code in branches._disabled_in
    assert len(within(branches._collecting, source_to_trace)) == 1


@needs_monitoring
def test_branch_callbacks_when_nothing_is_collecting(monkeypatch):
    code = source_to_trace.__code__
    monkeypatch.setattr(branches, "_collecting", None)
    monkeypatch.setattr(branches, "_disabled_in", set())
    # we can only stop hearing about it where that doesn't lose the other direction
    assert branches._on_combined_branch(code, 0, 2) is None
    assert branches._on_branch(code, 0, 2) is sys.monitoring.DISABLE
    assert code in branches._disabled_in


@needs_monitoring
def test_reenabling_branches_restores_their_local_events(monkeypatch):
    assert branches._install()
    code = source_to_trace.__code__
    monkeypatch.setattr(branches, "_disabled_in", {code})
    branches._reenable_branches()
    events = sys.monitoring.get_local_events(branches.TOOL_ID, code)
    assert events == branches._LOCAL_EVENTS
    assert code not in branches._disabled_in


@needs_monitoring
def test_stops_listening_when_the_interpreter_exits(monkeypatch):
    calls = []
    monkeypatch.setattr(
        sys.monitoring, "set_events", lambda *args: calls.append(("events", *args))
    )
    monkeypatch.setattr(
        sys.monitoring,
        "register_callback",
        lambda *args: calls.append(("callback", *args)),
    )
    branches._uninstall()
    assert calls[0] == ("events", branches.TOOL_ID, 0)
    assert {callback for *_, callback in calls[1:]} == {None}
    assert len(calls) == 2 + len(branches._BRANCH_EVENTS)


@pytest.mark.parametrize("coverage", [Coverage.NONE, Coverage.LINES, Coverage.BRANCHES])
def test_observations_include_branches_only_on_request(coverage):
    observations = []
    config = ObservabilityConfig(coverage=coverage, callbacks=(observations.append,))

    @given(st.integers())
    @settings(observability=config, database=None, max_examples=5)
    def test(n):
        pass

    test()
    test_cases = [obs for obs in observations if obs.type == "test_case"]
    assert test_cases
    for observation in test_cases:
        collected = observation.metadata.coverage_branches
        if coverage is Coverage.BRANCHES:
            assert isinstance(collected, frozenset)
        else:
            assert collected is None
        assert "coverage_branches" not in observation.metadata.to_json()
