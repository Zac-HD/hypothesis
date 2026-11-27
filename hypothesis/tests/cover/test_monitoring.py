# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import sys
from contextlib import contextmanager

import pytest

from hypothesis import given, strategies as st
from hypothesis.errors import HypothesisWarning
from hypothesis.internal import scrutineer
from hypothesis.internal.compat import PYPY
from hypothesis.internal.scrutineer import MONITORING_TOOL_ID, Tracer


def collatz_steps(n):
    steps = 0
    while n != 1:
        if n % 2:
            n = 3 * n + 1
        else:
            n //= 2
        steps += 1
    return steps


@contextmanager
def using_tool_id(tool_id, tool_name):
    try:
        sys.monitoring.use_tool_id(tool_id, tool_name)
        yield
    finally:
        sys.monitoring.free_tool_id(tool_id)


@pytest.mark.skipif(sys.version_info[:2] < (3, 12), reason="new namespace")
@pytest.mark.skipif(PYPY, reason="scrutineer is disabled on PyPy")
def test_monitoring_warns_on_registered_tool_id(warns_or_raises):

    # scrutineer can't run if something has already registered its tool id.
    with (
        using_tool_id(MONITORING_TOOL_ID, "rogue"),
        warns_or_raises(HypothesisWarning, match=r"already taken by tool rogue"),
    ):

        @given(st.integers())
        def f(n):
            raise AssertionError

        with pytest.raises(AssertionError):
            f()


@pytest.mark.skipif(sys.version_info[:2] < (3, 12), reason="new namespace")
@pytest.mark.skipif(PYPY, reason="scrutineer is disabled on PyPy")
def test_tracer_clears_monitoring_state_on_exit():
    if sys.monitoring.get_tool(MONITORING_TOOL_ID) is not None:
        pytest.skip("monitoring tool id is already in use")

    code = collatz_steps.__code__
    with Tracer(should_trace=True):
        assert sys.monitoring.get_events(MONITORING_TOOL_ID) != 0
        collatz_steps(27)
        assert sys.monitoring.get_local_events(MONITORING_TOOL_ID, code) != 0

    assert sys.monitoring.get_tool(MONITORING_TOOL_ID) is None
    with using_tool_id(MONITORING_TOOL_ID, "test"):
        assert sys.monitoring.get_events(MONITORING_TOOL_ID) == 0
        assert sys.monitoring.get_local_events(MONITORING_TOOL_ID, code) == 0
    for event in scrutineer.MONITORING_EVENTS:
        assert sys.monitoring.register_callback(MONITORING_TOOL_ID, event, None) is None


class CountingTracer(Tracer):
    __slots__ = ("calls",)

    def __init__(self):
        super().__init__(should_trace=True)
        self.calls = 0

    def trace_line(self, code, line_number):
        self.calls += 1
        return super().trace_line(code, line_number)

    def trace_branch(self, code, source, destination):
        self.calls += 1
        return super().trace_branch(code, source, destination)


@pytest.mark.skipif(sys.version_info[:2] < (3, 12), reason="new namespace")
@pytest.mark.skipif(PYPY, reason="scrutineer is disabled on PyPy")
def test_tracer_only_traces_each_location_once():
    if sys.monitoring.get_tool(MONITORING_TOOL_ID) is not None:
        pytest.skip("monitoring tool id is already in use")

    # On 3.12 and 3.13 we can't disable a branch until it has gone both ways,
    # so the `while` loop is traced on each iteration.
    limit = 20 if sys.version_info[:2] >= (3, 14) else 111 + 20
    with CountingTracer() as tracer:
        assert collatz_steps(27) == 111
    assert 0 < tracer.calls < limit

    # ...but that's once per tracer, so we see everything again next time.
    with CountingTracer() as second:
        collatz_steps(27)
    assert second.calls == tracer.calls
    assert second.branches == tracer.branches
