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

import pytest

from hypothesis import given, settings, strategies as st
from hypothesis.errors import HypothesisWarning
from hypothesis.internal import branches
from hypothesis.internal.branches import TOOL_ID
from hypothesis.internal.compat import PYPY

from tests.common.utils import skipif_threading

pytestmark = [
    pytest.mark.skipif(sys.version_info[:2] < (3, 12), reason="new namespace"),
    pytest.mark.skipif(PYPY, reason="we don't trace on PyPy"),
]


def listening_to_lines():
    return bool(sys.monitoring.get_events(TOOL_ID) & sys.monitoring.events.LINE)


def test_monitoring_warns_on_registered_tool_id(warns_or_raises):
    # we can't trace if something else has registered our tool id.
    branches.uninstall()
    sys.monitoring.use_tool_id(TOOL_ID, "rogue")
    try:
        with warns_or_raises(HypothesisWarning, match=r"already taken by tool rogue"):

            @given(st.integers())
            def f(n):
                raise AssertionError

            with pytest.raises(AssertionError):
                f()
    finally:
        sys.monitoring.free_tool_id(TOOL_ID)


@skipif_threading
def test_passing_tests_never_listen_to_lines():
    branches.stop_line_events()
    listening = set()

    @given(st.integers())
    def f(n):
        listening.add(listening_to_lines())

    f()
    assert listening == {False}
    assert not listening_to_lines()


@skipif_threading
def test_failing_tests_listen_to_lines_until_they_finish(monkeypatch):
    branches.uninstall()
    registered = []
    use_tool_id = sys.monitoring.use_tool_id

    def counting_use_tool_id(tool_id, name):
        registered.append(tool_id)
        use_tool_id(tool_id, name)

    monkeypatch.setattr(sys.monitoring, "use_tool_id", counting_use_tool_id)
    listening = []

    # no database, so that the failure is found and shrunk rather than replayed
    @settings(database=None)
    @given(st.lists(st.integers()))
    def f(xs):
        listening.append(listening_to_lines())
        assert sum(xs) < 100

    with pytest.raises(AssertionError):
        f()

    # every test case after the first failure was traced, under one registration
    assert not listening[0]
    first_traced = listening.index(True)
    assert len(listening) > first_traced + 10
    assert all(listening[first_traced:-1])
    assert registered == [TOOL_ID]
    # and we stop as soon as the test is done, without giving up our tool id
    assert not listening_to_lines()
    assert sys.monitoring.get_tool(TOOL_ID) == branches.TOOL_NAME


@skipif_threading
def test_test_inside_a_failing_test_does_not_stop_it_listening():
    listening = []

    @settings(database=None, max_examples=5)
    @given(st.integers())
    def inner(n):
        pass

    @settings(database=None)
    @given(st.lists(st.integers()))
    def outer(xs):
        inner()
        listening.append(listening_to_lines())
        assert sum(xs) < 100

    with pytest.raises(AssertionError):
        outer()
    first_traced = listening.index(True)
    assert all(listening[first_traced:-1])
    assert not listening_to_lines()
