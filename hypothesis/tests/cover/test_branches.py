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
import threading
from types import SimpleNamespace

import pytest

from hypothesis import given, settings, strategies as st
from hypothesis.internal import branches
from hypothesis.internal.branches import Branch, BranchTracer, Location, Tracer
from hypothesis.internal.observability import Coverage, ObservabilityConfig

from tests.common.utils import skipif_emscripten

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
        monitoring.set_local_events(tool, code, branches._BRANCH_EVENT_SET)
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


def frame(filename, lineno):
    return SimpleNamespace(
        f_code=SimpleNamespace(co_filename=filename), f_lineno=lineno
    )


def test_trace_function_collects_branches(monkeypatch):
    monkeypatch.setattr(branches, "should_trace", lambda fname: fname == "traced.py")
    tracer = Tracer(branches=True)
    # we don't ask for line events in frames which we won't trace
    assert tracer._trace(frame("other.py", 1), "call", None) is None
    assert tracer._trace(frame("traced.py", 1), "call", None) == tracer._trace
    for lineno in (1, 2):
        assert tracer._trace(frame("traced.py", lineno), "line", None) is None
    (branch,) = tracer.branches
    assert (branch.start.line, branch.end.line) == (1, 2)
    assert not tracer.arcs


def test_trace_function_collects_arcs():
    tracer = Tracer(arcs=True)
    tracer._collects_lines = True
    assert tracer._trace(frame("other.py", 1), "call", None) == tracer._trace
    for filename, lineno in [("a.py", 1), (branches.__file__, 2), ("<string>", 3)]:
        assert tracer._trace(frame(filename, lineno), "line", None) is None
    assert tracer.arcs == {(None, ("a.py", 1))}
    assert tracer.lines == {("a.py", 1)}
    assert not tracer.branches


def test_trace_function_survives_a_recursion_error(monkeypatch):
    def recursion_error(fname):
        raise RecursionError

    monkeypatch.setattr(branches, "should_trace", recursion_error)
    assert Tracer(branches=True)._trace(frame("a.py", 1), "call", None) is None


@needs_monitoring
def test_py_start_enables_branch_events_only_where_we_trace(monkeypatch):
    assert branches._install()
    code = source_to_trace.__code__
    get = sys.monitoring.get_local_events
    sys.monitoring.set_local_events(branches.TOOL_ID, code, 0)
    monkeypatch.setattr(branches, "_local_branches", True)
    monkeypatch.setattr(branches, "_local_lines", False)
    monkeypatch.setattr(branches, "should_trace", lambda fname: False)
    assert branches._on_py_start(code, 0) is sys.monitoring.DISABLE
    assert get(branches.TOOL_ID, code) == 0
    # nor where we would, when nobody has asked for branches
    monkeypatch.setattr(branches, "should_trace", lambda fname: True)
    monkeypatch.setattr(branches, "_local_branches", False)
    assert branches._on_py_start(code, 0) is sys.monitoring.DISABLE
    assert get(branches.TOOL_ID, code) == 0
    # we leave them enabled, as they would be if we hadn't interfered
    monkeypatch.setattr(branches, "_local_branches", True)
    assert branches._on_py_start(code, 0) is sys.monitoring.DISABLE
    assert get(branches.TOOL_ID, code) == branches._BRANCH_EVENT_SET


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
    monkeypatch.setattr(branches, "_disabled_in", {})
    assert branches._on_branch(code, source, destination) is None
    assert id(code) not in branches._disabled_in
    assert branches._on_branch(code, source, destination) is sys.monitoring.DISABLE
    assert id(code) in branches._disabled_in
    assert len(within(branches._collecting, source_to_trace)) == 1


@needs_monitoring
def test_branch_callbacks_when_nothing_is_collecting(monkeypatch):
    code = source_to_trace.__code__
    monkeypatch.setattr(branches, "_collecting", None)
    monkeypatch.setattr(branches, "_disabled_in", {})
    monkeypatch.setattr(branches, "_local_branches", False)
    for callback in (branches._on_combined_branch, branches._on_branch):
        assert callback(code, 0, 2) is sys.monitoring.DISABLE
        assert branches._disabled_in.pop(id(code)) is code
    # if the next tracer is likely to want it, and we'd lose the other direction
    monkeypatch.setattr(branches, "_local_branches", True)
    assert branches._on_combined_branch(code, 0, 2) is None
    assert id(code) not in branches._disabled_in


@needs_monitoring
def test_reenabling_restores_local_events(monkeypatch):
    assert branches._install()
    code = source_to_trace.__code__
    monkeypatch.setattr(branches, "_disabled_in", {id(code): code})
    monkeypatch.setattr(branches, "_local_branches", True)
    monkeypatch.setattr(branches, "_local_lines", False)
    branches._reenable()
    events = sys.monitoring.get_local_events(branches.TOOL_ID, code)
    assert events == branches._BRANCH_EVENT_SET
    assert id(code) not in branches._disabled_in


def line_events(code=None):
    if code is None:
        events = sys.monitoring.get_events(branches.TOOL_ID)
    else:
        events = sys.monitoring.get_local_events(branches.TOOL_ID, code)
    return bool(events & sys.monitoring.events.LINE)


def lines_of(function):
    code = function.__code__
    return {(code.co_filename, line) for _, _, line in code.co_lines() if line} - {
        (code.co_filename, code.co_firstlineno)
    }


@needs_monitoring
def test_collects_the_lines_of_each_use():
    tracer = Tracer(lines=True)
    seen = []
    for _ in range(3):
        with tracer:
            loop(100)
            # we hear about each line once, so don't need to hear about them all
            assert not line_events()
        seen.append(tracer.lines & lines_of(loop))
        assert not tracer.arcs
        assert not tracer.branches
    assert seen[0] == seen[1] == seen[2] == lines_of(loop)
    assert line_events(loop.__code__)


@needs_monitoring
def test_collects_arcs_in_order():
    with Tracer(arcs=True) as tracer:
        source_to_trace(True)
        assert line_events()
    arcs = {
        (a and a[1], b[1])
        for a, b in tracer.arcs
        if b[0] == __file__ and (a is None or a[0] == __file__)
    }
    first = source_to_trace.__code__.co_firstlineno
    assert (first + 1, first + 2) in arcs
    assert (None, first + 1) not in arcs
    assert any(a is None for a, _ in tracer.arcs)
    # the lines are those which the arcs join
    assert {line for arc in tracer.arcs for line in arc if line} == tracer.lines
    assert lines_of(source_to_trace) - tracer.lines == {(__file__, first + 3)}


@needs_monitoring
def test_listens_to_every_line_until_arcs_are_not_wanted():
    branches.stop_line_events()
    assert not line_events()
    arcs = Tracer(arcs=True)
    with arcs:
        assert line_events()
    # the next test case will probably want them too
    assert line_events()
    with arcs:
        source_to_trace(True)
    assert arcs.arcs
    with Tracer(branches=True):
        assert not line_events()
    with arcs:
        assert line_events()
        # this can't stop us while a tracer is using them
        branches.stop_line_events()
        assert line_events()
    branches.stop_line_events()
    assert not line_events()


@needs_monitoring
def test_lines_are_collected_again_after_collecting_arcs():
    lines = Tracer(lines=True)
    with lines:
        loop(10)
    with Tracer(arcs=True) as arcs:
        loop(10)
    branches.stop_line_events()
    with lines:
        loop(10)
    assert lines_of(loop) <= lines.lines
    assert lines_of(loop) <= arcs.lines


@needs_monitoring
def test_code_loses_the_events_which_nobody_wants():
    code = loop.__code__

    def local_events():
        return sys.monitoring.get_local_events(branches.TOOL_ID, code)

    with Tracer(lines=True):
        loop(10)
    assert local_events() == sys.monitoring.events.LINE
    for _ in range(2):
        with Tracer(branches=True) as tracer:
            loop(10)
    assert local_events() == branches._BRANCH_EVENT_SET
    assert within(tracer.branches, loop)
    for _ in range(2):
        with Tracer(arcs=True):
            loop(10)
    assert local_events() == 0
    branches.stop_line_events()
    with Tracer(lines=True, branches=True) as tracer:
        loop(10)
    assert lines_of(loop) <= tracer.lines
    assert within(tracer.branches, loop)
    assert local_events() == sys.monitoring.events.LINE | branches._BRANCH_EVENT_SET


@needs_monitoring
def test_inner_tracer_keeps_the_events_which_the_outer_one_wants():
    with Tracer(branches=True) as outer:
        with Tracer(lines=True) as inner:
            loop(10)
        loop(10)
    assert lines_of(loop) <= inner.lines
    assert within(outer.branches, loop)
    with Tracer(lines=True) as outer:
        with Tracer(branches=True) as inner:
            loop(10)
        source_to_trace(True)
    assert within(inner.branches, loop)
    assert lines_of(loop) <= outer.lines
    assert lines_of(source_to_trace) & outer.lines


@needs_monitoring
@pytest.mark.parametrize("outer_kwargs", [{"arcs": True}, {"lines": True}])
def test_outer_tracer_keeps_collecting_lines(outer_kwargs):
    with Tracer(**outer_kwargs) as outer:
        with Tracer(arcs=True, lines=True) as inner:
            source_to_trace(True)
        with Tracer(arcs=True, branches=True) as both:
            source_to_trace(True)
    assert not inner.lines
    assert not inner.arcs
    assert not both.lines
    assert within(both.branches, source_to_trace)
    first = source_to_trace.__code__.co_firstlineno
    assert (__file__, first + 2) in outer.lines
    branches.stop_line_events()


@needs_monitoring
@skipif_emscripten
def test_only_one_thread_traces_at_a_time():
    other = Tracer(arcs=True, lines=True, branches=True)

    def trace():
        with other:
            source_to_trace(True)

    with Tracer(branches=True):
        thread = threading.Thread(target=trace)
        thread.start()
        thread.join()
    assert not other.lines
    assert not other.branches
    # and it didn't disturb the tracer which was running
    assert branches._owner is None
    with other:
        source_to_trace(True)
    assert other.lines
    branches.stop_line_events()


@needs_monitoring
def test_line_callback(monkeypatch):
    disable = sys.monitoring.DISABLE
    code = SimpleNamespace(co_filename="a.py")
    monkeypatch.setattr(branches, "_disabled_in", {})
    monkeypatch.setattr(branches, "_global_lines", False)
    monkeypatch.setattr(branches, "_collecting_arcs", None)
    monkeypatch.setattr(branches, "_collecting_lines", None)

    hypothesis_code = SimpleNamespace(co_filename=branches.__file__)
    assert branches._on_line(hypothesis_code, 1) is disable
    assert id(code) not in branches._disabled_in

    # nobody is listening, so we stop hearing about it
    assert branches._on_line(code, 1) is disable
    assert branches._disabled_in.pop(id(code)) is code

    # unless we are between test cases which all want every line
    monkeypatch.setattr(branches, "_global_lines", True)
    assert branches._on_line(code, 1) is None
    assert id(code) not in branches._disabled_in
    monkeypatch.setattr(branches, "_global_lines", False)

    lines = set()
    monkeypatch.setattr(branches, "_collecting_lines", lines)
    assert branches._on_line(code, 1) is disable
    assert lines == {("a.py", 1)}
    assert branches._disabled_in.pop(id(code)) is code

    tracer = Tracer(arcs=True)
    monkeypatch.setattr(branches, "_collecting_arcs", tracer)
    assert branches._on_line(code, 1) is None
    assert branches._on_line(code, 2) is None
    assert tracer.arcs == {(None, ("a.py", 1)), (("a.py", 1), ("a.py", 2))}
    assert id(code) not in branches._disabled_in


@needs_monitoring
def test_py_start_enables_line_events_when_we_want_them(monkeypatch):
    assert branches._install()
    code = source_to_trace.__code__
    monkeypatch.setattr(branches, "should_trace", lambda fname: False)
    monkeypatch.setattr(branches, "_local_lines", True)
    try:
        branches._on_py_start(code, 0)
        assert line_events(code)
    finally:
        sys.monitoring.set_local_events(branches.TOOL_ID, code, 0)


@needs_monitoring
def test_can_give_up_our_tool_id_and_take_it_again():
    with Tracer(branches=True, arcs=True):
        pass
    assert sys.monitoring.get_tool(branches.TOOL_ID) == branches.TOOL_NAME
    assert Tracer.can_trace()
    branches.uninstall()
    branches.uninstall()
    assert sys.monitoring.get_tool(branches.TOOL_ID) is None
    assert sys.monitoring.get_events(branches.TOOL_ID) == 0
    assert Tracer.can_trace()
    # code which we had seen before is traced again
    with Tracer(branches=True, lines=True) as tracer:
        source_to_trace(True)
    assert within(tracer.branches, source_to_trace)
    assert tracer.lines


@needs_monitoring
def test_cannot_trace_if_another_tool_has_our_id():
    branches.uninstall()
    sys.monitoring.use_tool_id(branches.TOOL_ID, "rogue")
    try:
        assert not Tracer.can_trace()
        with Tracer(arcs=True, lines=True, branches=True) as tracer:
            source_to_trace(True)
        assert not tracer.lines
        assert not tracer.branches
        # and we do nothing to the other tool
        branches.stop_line_events()
        branches.uninstall()
        assert sys.monitoring.get_tool(branches.TOOL_ID) == "rogue"
    finally:
        sys.monitoring.free_tool_id(branches.TOOL_ID)


def test_cannot_trace_on_pypy(monkeypatch):
    monkeypatch.setattr(branches, "PYPY", True)
    assert not Tracer.can_trace()
    with Tracer(arcs=True, lines=True, branches=True) as tracer:
        source_to_trace(True)
    assert not tracer.lines
    assert not tracer.branches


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
