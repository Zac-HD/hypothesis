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

from tests.common.utils import skipif_threading

pytest_plugins = "pytester"

SUITE = """
import json
from pathlib import Path

import mycode
import pytest
from hypothesis import find, given, settings, strategies as st
from hypothesis.errors import NoSuchExample
from hypothesis.stateful import RuleBasedStateMachine, rule

settings.register_profile("d", derandomize=True, database=None, max_examples=500)
settings.load_profile("d")
seen = {"function": [], "stateful": [], "find": []}

@given(st.text(max_size=12), st.integers())
def test_function(s, n):
    seen["function"].append([s, n])

class Machine(RuleBasedStateMachine):
    @rule(n=st.integers())
    def add(self, n):
        seen["stateful"].append(n)

Machine.TestCase.settings = settings(max_examples=50)
TestMachine = Machine.TestCase

def test_find():
    with pytest.raises(NoSuchExample):
        find(st.integers(), lambda n: seen["find"].append(n), settings=settings())

def test_write():
    Path("seen.json").write_text(json.dumps(seen), encoding="utf-8")
"""


@skipif_threading
def test_derandomized_tests_ignore_unrelated_imports(testdir):
    testdir.makepyfile(
        mycode="x = (987654321, 'under-test')",
        unrelated="x = (123456789, 'unrelated')",
        test_a_unrelated="import unrelated\ndef test(): pass",
        test_suite=SUITE,
    )

    def run(*args):
        testdir.runpytest_subprocess(*args).assert_outcomes(passed=len(args) + 3)
        return json.loads(testdir.tmpdir.join("seen.json").read_text("utf-8"))

    alone = run("test_suite.py")
    assert alone == run("test_a_unrelated.py", "test_suite.py")
    assert "under-test" in {s for s, _ in alone["function"]}
    for key in ("stateful", "find"):
        assert 987654321 in alone[key]
