# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""pytest plugin: force uniform Hypothesis settings and record a per-test coverage curve."""

import json
import os
import time

import pytest

from hypothesis import HealthCheck, Phase, is_hypothesis_test, settings
from hypothesis.internal.observability import (
    ObservabilityConfig,
    add_observability_callback,
)

N = int(os.environ.get("BENCH_MAX_EXAMPLES", "500"))
OUT = os.environ["BENCH_OUT"]
CHECKPOINTS = (1, 10, 50, 100, 250, 500, 1000, 2500, 5000, 10000)
OVERRIDES = dict(
    max_examples=N,
    deadline=None,
    database=None,
    suppress_health_check=list(HealthCheck),
    phases=[Phase.generate],
    derandomize=False,
    observability=ObservabilityConfig(coverage=True),
)
state = None


def is_test_file(path):
    name = os.path.basename(path)
    return (
        "/tests/" in path
        or "/test/" in path
        or name.startswith(("test_", "conftest"))
        or name.endswith("_test.py")
    )


def new_state():
    return {
        "cases": 0,
        "status": {},
        "lines": set(),
        "fingerprints": set(),
        "last_new": -1,
        "curve": {},
        "gen": 0.0,
        "exec": 0.0,
    }


def on_observation(obs):
    if state is None or getattr(obs, "type", None) != "test_case":
        return
    s = state
    i = s["cases"]
    s["cases"] += 1
    s["status"][str(obs.status)] = s["status"].get(str(obs.status), 0) + 1
    for k, v in (obs.timing or {}).items():
        s["exec" if k.startswith("execute") else "gen"] += v
    here = {
        (f, l)
        for f, ls in (obs.coverage or {}).items()
        if not is_test_file(f)
        for l in ls
    }
    s["fingerprints"].add(hash(frozenset(here)))
    if here - s["lines"]:
        s["lines"] |= here
        s["last_new"] = i
    if s["cases"] in CHECKPOINTS:
        s["curve"][s["cases"]] = len(s["lines"])


add_observability_callback(on_observation)


def pytest_collection_modifyitems(config, items):
    # A repo's own pytest-timeout limit would cut long runs short.
    no_timeout = config.pluginmanager.hasplugin("timeout")
    for item in items:
        if no_timeout:
            item.add_marker(pytest.mark.timeout(0), append=False)
        fn = getattr(item, "obj", None)
        if fn is None or not is_hypothesis_test(fn):
            continue
        target = getattr(fn, "__func__", fn)
        old = (
            getattr(target, "_hypothesis_internal_use_settings", None)
            or settings.default
        )
        target._hypothesis_internal_use_settings = settings(old, **OVERRIDES)
        cls = getattr(item, "cls", None)
        if cls is not None and isinstance(getattr(cls, "settings", None), settings):
            cls.settings = settings(cls.settings, **OVERRIDES)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    global state
    state = new_state()
    t0 = time.perf_counter()
    yield
    item._bench = (state, time.perf_counter() - t0)
    state = None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    if report.when != "call" and not (
        report.when == "setup" and report.outcome != "passed"
    ):
        return
    s, secs = getattr(item, "_bench", (new_state(), 0.0))
    rec = {
        "node": item.nodeid,
        "outcome": (
            report.outcome if report.when == "call" else f"setup-{report.outcome}"
        ),
        "error": None if report.outcome == "passed" else str(report.longrepr)[-1500:],
        "seconds": round(secs, 3),
        "cases": s["cases"],
        "status": s["status"],
        "lines": len(s["lines"]),
        "fingerprints": len(s["fingerprints"]),
        "last_new": s["last_new"],
        "curve": s["curve"],
        "gen_seconds": round(s["gen"], 4),
        "exec_seconds": round(s["exec"], 4),
    }
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
