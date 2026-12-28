# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""pytest plugin which replays a corpus, to find when each branch was first covered.

This has a tracer of its own, because HypoFuzz's idea of a behavior can change
between versions. It relies on as few internals of Hypothesis as possible, since
they have to exist in every version that we want to compare.
"""

import base64
import json
import os
import sys
from functools import cache
from pathlib import Path

import pytest

from hypothesis import HealthCheck, Phase, is_hypothesis_test, settings
from hypothesis.database import ExampleDatabase, choices_from_bytes
from hypothesis.internal.conjecture.choice import choices_key
from hypothesis.internal.conjecture.engine import ConjectureRunner

TOOL_ID = 4  # Hypothesis uses 3
EVENTS = sys.monitoring.events
SOURCES = [Path(p) for p in json.loads(os.environ["FUZZ_BENCH_SOURCES"])]

corpus = {}
for seconds, value in json.loads(
    Path(os.environ["FUZZ_BENCH_CORPUS"]).read_text(encoding="utf-8")
):
    corpus.setdefault(base64.b64decode(value), seconds)
saved_at = {
    choices_key(choices): seconds
    for value, seconds in corpus.items()
    if (choices := choices_from_bytes(value)) is not None
}
covered = set()
first_covered = {}
replayed = set()


class Corpus(ExampleDatabase):
    def fetch(self, key):
        if not key.endswith((b".secondary", b".pareto", b".unfinished")):
            yield from corpus

    def save(self, key, value):
        pass

    def delete(self, key, value):
        pass


@cache
def source_of(filename):
    path = Path(filename)
    if "site-packages" in path.parts:
        return None
    for source in SOURCES:
        if path.is_relative_to(source):
            return path.relative_to(source).as_posix()
    return None


def on_branch(code, offset, destination):
    source = source_of(code.co_filename)
    if source is None:
        return sys.monitoring.DISABLE
    covered.add(
        f"{source}:{code.co_firstlineno}:{code.co_qualname}:{offset}:{destination}"
    )


original_test_function = ConjectureRunner.cached_test_function


def cached_test_function(self, choices, **kwargs):
    covered.clear()
    try:
        return original_test_function(self, choices, **kwargs)
    finally:
        key = choices_key(tuple(choices))
        if key in saved_at:
            replayed.add(key)
            for branch in covered:
                first_covered[branch] = min(
                    saved_at[key], first_covered.get(branch, float("inf"))
                )


ConjectureRunner.cached_test_function = cached_test_function


def pytest_collection_modifyitems(items):
    replay_only = {
        "database": Corpus(),
        "deadline": None,
        "derandomize": False,
        "max_examples": 10**7,
        "phases": [Phase.reuse],
        "suppress_health_check": list(HealthCheck),
    }
    for item in items:
        test = getattr(item, "obj", None)
        if not is_hypothesis_test(test):
            continue
        test = getattr(test, "__func__", test)
        name = "_hypothesis_internal_use_settings"
        setattr(test, name, settings(getattr(test, name, None), **replay_only))
        # and for stateful tests, which are configured by an attribute
        if isinstance(getattr(item.cls, "settings", None), settings):
            item.cls.settings = settings(item.cls.settings, **replay_only)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    monitoring = sys.monitoring
    monitoring.use_tool_id(TOOL_ID, "hypothesis-fuzz-benchmark")
    monitoring.register_callback(TOOL_ID, EVENTS.BRANCH, on_branch)
    monitoring.set_events(TOOL_ID, EVENTS.BRANCH)
    yield
    monitoring.set_events(TOOL_ID, 0)
    monitoring.free_tool_id(TOOL_ID)
    result = {
        "branches": first_covered,
        "entries": len(saved_at),
        "replayed": len(replayed),
    }
    Path(os.environ["FUZZ_BENCH_OUT"]).write_text(json.dumps(result), encoding="utf-8")
