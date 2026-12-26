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
import subprocess
import sys

import pytest

from hypothesis.configuration import storage_directory
from hypothesis.internal.crashes import ChoiceLog, recover_choices

pytestmark = pytest.mark.skipif(
    not hasattr(os, "fork"), reason="requires fcntl and os.fork"
)

PRELUDE = """
import ctypes
import os
import time

from hypothesis import given, settings, strategies as st
from hypothesis.database import DirectoryBasedExampleDatabase
from hypothesis.stateful import RuleBasedStateMachine, precondition, rule

settings.register_profile(
    "crashes", database=DirectoryBasedExampleDatabase("examples"), deadline=None
)
settings.load_profile("crashes")
"""

ARGUMENTS = """
@given(st.lists(st.integers()))
def test(ls):
    if sum(ls) > 1000 and "FIXED" not in os.environ:
        ctypes.string_at(0)
"""

DRAWS = """
@given(st.data())
def test(data):
    n = data.draw(st.integers())
    s = data.draw(st.text())
    if n > 100 and len(s) > 2:
        os._exit(3)
"""

STATEFUL = """
class Machine(RuleBasedStateMachine):
    n = 0

    @rule(x=st.integers())
    def add(self, x):
        self.n += 1

    @rule()
    def clear(self):
        self.n = 0

    @precondition(lambda self: self.n >= 3)
    @rule()
    def crash(self):
        ctypes.string_at(0)

test = Machine.TestCase("runTest").runTest
"""


@pytest.fixture
def run(tmp_path):
    def inner(code, **env):
        return subprocess.run(
            [sys.executable, "-c", f"{PRELUDE}\n{code}\ntest()"],
            cwd=tmp_path,
            env={
                **os.environ,
                "HYPOTHESIS_STORAGE_DIRECTORY": str(tmp_path / "storage"),
                **env,
            },
            capture_output=True,
            text=True,
            timeout=120,
        )

    return inner


@pytest.mark.parametrize(
    "code, returncode, expected",
    [
        (ARGUMENTS, -11, ["killed by SIGSEGV", "in string_at", "ls=[1001],"]),
        (DRAWS, 3, ["exited with status 3", "Draw 1: 101", "Draw 2: '000'"]),
        (STATEFUL, -11, ["killed by SIGSEGV", "in crash", "state.add(x=0)\n" * 3]),
    ],
)
def test_shrinks_crashes_from_an_earlier_process(run, code, returncode, expected):
    first = run(code)
    assert first.returncode == returncode
    assert "Failing test case" not in first.stderr

    # The second run finds and shrinks the crash, and the third just replays it.
    for _ in range(2):
        result = run(code)
        assert result.returncode == 1
        for text in ["ProcessCrash", *expected]:
            assert text in result.stderr


def test_forgets_crashes_which_have_been_fixed(run):
    run(ARGUMENTS)
    assert run(ARGUMENTS).returncode == 1
    assert run(ARGUMENTS, FIXED="1").returncode == 0


def test_does_not_blame_a_test_case_which_was_only_unlucky(run, tmp_path):
    # e.g. a CI timeout, rather than something the test case did
    code = """
@given(st.integers())
def test(n):
    if not os.path.exists("killed"):
        open("killed", "w").close()
        os.kill(os.getpid(), 9)
"""
    assert run(code).returncode == -9
    assert run(code).returncode == 0
    assert list((tmp_path / "storage" / "in-flight").iterdir()) == []


def test_does_not_recover_from_a_live_process():
    log = ChoiceLog(b"live")
    log.append(1)
    assert list(recover_choices(b"live")) == []
    log.close()
    assert not list(storage_directory("in-flight").path.glob(log.path.name))
