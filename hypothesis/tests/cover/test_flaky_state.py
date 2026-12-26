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
from functools import lru_cache

import pytest

from hypothesis import given, settings, strategies as st
from hypothesis.errors import Flaky, FlakyFailure
from hypothesis.internal.flaky_state import StateSnapshot

PREFIX = "This state changed while"
COUNTER = 0
SEEN = set()


def explanation(test, error=FlakyFailure):
    with pytest.raises(error) as err:
        settings(database=None)(test)()
    notes = [note for note in err.value.__notes__ if note.startswith(PREFIX)]
    assert len(notes) <= 1
    return "".join(notes)


def test_explains_changed_global():
    @given(st.integers())
    def test(n):
        global COUNTER
        COUNTER += 1
        assert COUNTER > 1

    assert "- COUNTER changed from 0 to " in explanation(test)


def test_explains_changed_closure():
    calls = []

    @given(st.integers())
    def test(n):
        calls.append(n)
        assert len(calls) > 1

    assert "- calls changed from list of length 0 to" in explanation(test)


def test_explains_changed_attribute():
    class Test:
        calls = 0

        @settings(database=None)
        @given(st.integers())
        def test(self, n):
            self.calls += 1
            assert self.calls > 1

    with pytest.raises(FlakyFailure) as err:
        Test().test()
    assert "- self.calls was added" in "\n".join(err.value.__notes__)


def test_explains_populated_cache():
    calls = []

    @lru_cache
    def cached():
        calls.append(None)

    @given(st.integers())
    def test(n):
        before = len(calls)
        cached()
        assert len(calls) == before

    assert "- cached.cache_info() changed from" in explanation(test)


def test_does_not_show_environment_variables(monkeypatch):
    monkeypatch.setenv("SECRET", "hunter2")

    @given(st.integers())
    def test(n):
        old, os.environ["SECRET"] = os.environ["SECRET"], "hunter3"
        assert old == "hunter3"

    message = explanation(test)
    assert "- os.environ['SECRET'] was changed" in message
    assert "hunter" not in message


def test_explains_flaky_strategies():
    @st.composite
    def strategy(draw):
        draw(st.booleans())
        draw(st.text() if SEEN else st.integers())
        SEEN.add(1)

    @given(strategy())
    def test(_):
        pass

    # The test doesn't refer to SEEN, but it's in the same module
    message = explanation(test, Flaky)
    assert "- SEEN changed from set of length 0 to" in message


def test_does_not_explain_if_nothing_changed():
    results = iter([False])

    @given(st.integers())
    def test(n):
        assert next(results, True)

    assert explanation(test) == ""


def test_limits_number_of_changes():
    class Runner:
        pass

    runner = Runner()
    snapshot = StateSnapshot(test_limits_number_of_changes, runner)
    vars(runner).update({f"attr{i}": i for i in range(50)})
    err = Flaky()
    snapshot.explain(err)
    [note] = err.__notes__
    assert note.endswith("- self.attr9 was added\n  - ... and 40 others")


def test_describes_removed_and_replaced_state():
    class Runner:
        pass

    runner = Runner()
    runner.removed = 1
    runner.replaced = [1]
    snapshot = StateSnapshot(None, runner)
    del runner.removed
    runner.replaced[0] = 2
    err = Flaky()
    snapshot.explain(err)
    [note] = err.__notes__
    assert "- self.removed was removed" in note
    assert "- self.replaced was changed" in note
