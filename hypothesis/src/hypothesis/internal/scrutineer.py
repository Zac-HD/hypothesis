# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import functools
import os
import re
import subprocess
import sys
import sysconfig
import types
import weakref
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from enum import IntEnum
from functools import lru_cache, reduce
from os import sep
from pathlib import Path
from typing import Self, TypeAlias

from hypothesis._settings import Phase, Verbosity
from hypothesis.internal.compat import PYPY
from hypothesis.internal.escalation import is_hypothesis_file

Location: TypeAlias = tuple[str, int]
Branch: TypeAlias = tuple[Location | None, Location]
Trace: TypeAlias = frozenset[Branch]


@functools.cache
def should_trace_file(fname: str) -> bool:  # pragma: no cover
    # fname.startswith("<") indicates runtime code-generation via compile,
    # e.g. compile("def ...", "<string>", "exec") in e.g. attrs methods.
    return not (is_hypothesis_file(fname) or fname.startswith("<"))


LineTable: TypeAlias = tuple[tuple[int, ...], tuple[int | None, ...]]
_line_tables: dict[int, tuple[weakref.ref, LineTable]] = {}


def _line_table(code: types.CodeType) -> LineTable:
    """Return the offsets at which each run of instructions starts, and the
    corresponding line numbers."""
    # Hashing a code object is slow enough to matter here, so we cache on the id.
    key = id(code)
    if key not in _line_tables or _line_tables[key][0]() is not code:
        starts, _, lines = zip(*code.co_lines(), strict=True)
        ref = weakref.ref(code, lambda _: _line_tables.pop(key, None))
        _line_tables[key] = (ref, (starts, lines))
    return _line_tables[key][1]


# where possible, we'll use 3.12's new sys.monitoring module for low-overhead
# coverage instrumentation; on older python versions we'll use sys.settrace.
# tool_id = 1 is designated for coverage, but we intentionally choose a
# non-reserved tool id so we can co-exist with coverage tools.
MONITORING_TOOL_ID = 3
if hasattr(sys, "monitoring"):  # pragma: no branch  # always true on Python >= 3.12
    _events = sys.monitoring.events
    MONITORING_EVENTS = {_events.PY_START: "trace_start", _events.LINE: "trace_line"}
    # Disabling a BRANCH event turns off both directions, so on 3.12 and 3.13
    # we can only do that after we've seen both of them.
    if hasattr(_events, "BRANCH_LEFT"):
        MONITORING_EVENTS[_events.BRANCH_LEFT] = "trace_branch"
        MONITORING_EVENTS[_events.BRANCH_RIGHT] = "trace_branch"
        DIRECTIONS_PER_BRANCH_EVENT = 1
    else:  # pragma: no cover
        MONITORING_EVENTS[_events.BRANCH] = "trace_branch"
        DIRECTIONS_PER_BRANCH_EVENT = 2
    # We watch every function call, and then trace only the code we care about.
    LOCAL_EVENTS = sum(MONITORING_EVENTS) - _events.PY_START


class Tracer:
    """A super-simple branch coverage tracer."""

    __slots__ = (
        "_branches",
        "_jumps",
        "_lines",
        "_previous_in_code",
        "_previous_location",
        "_should_trace",
        "_tried_and_failed_to_trace",
    )

    def __init__(self, *, should_trace: bool) -> None:
        self._branches: set[Branch] = set()
        self._lines: set[Location] = set()
        # Hashing a code object is far too slow to do in a monitoring callback,
        # so we key on the id and rely on _previous_in_code to keep it alive.
        # {id(code): (code, the last location we traced in that code object)}
        self._previous_in_code: dict[int, tuple[types.CodeType, Location | None]] = {}
        # {(id(code), source offset): destination offsets}
        self._jumps: dict[tuple[int, int], set[int]] = {}
        self._previous_location: Location | None = None
        self._tried_and_failed_to_trace = False
        self._should_trace = should_trace and self.can_trace()

    @staticmethod
    def can_trace() -> bool:
        if PYPY:
            return False
        if hasattr(sys, "monitoring"):
            return sys.monitoring.get_tool(MONITORING_TOOL_ID) is None
        return sys.gettrace() is None  # pragma: no cover  # only on Python < 3.12

    @property
    def branches(self) -> Trace:
        branches = set(self._branches)
        tables: dict[int, LineTable] = {}
        for (code_id, source), destinations in self._jumps.items():
            code, _ = self._previous_in_code[code_id]
            if code_id not in tables:
                tables[code_id] = _line_table(code)
            starts, lines = tables[code_id]
            fname = code.co_filename
            src = lines[bisect_right(starts, source) - 1]
            for destination in destinations:
                dst = lines[bisect_right(starts, destination) - 1]
                if src is not None and dst is not None:  # pragma: no branch
                    branches.add(((fname, src), (fname, dst)))
        return frozenset(branches)

    def trace(self, frame, event, arg):  # pragma: no cover  # only on Python < 3.12
        try:
            if event == "call":
                return self.trace
            elif event == "line":
                fname = frame.f_code.co_filename
                if should_trace_file(fname):
                    current_location = (fname, frame.f_lineno)
                    self._branches.add((self._previous_location, current_location))
                    self._previous_location = current_location
        except RecursionError:
            pass

    # sys.monitoring callbacks do not fire for other monitoring tools, so
    # coverage.py can't see the functions below.
    #
    # We return DISABLE so that each callback only fires once per location and
    # test case, which is much faster but means that we only see each line the
    # first time it runs.  The branches we record are therefore:
    #
    #   - from the caller, to the first line of each function
    #   - from the line we previously saw for the first time in the same
    #     function, which is usually but not always the line which ran before
    #   - each jump, so that we know about every way to get to a line even if
    #     we'd already seen it.

    def trace_start(
        self, code: types.CodeType, instruction_offset: int
    ) -> object:  # pragma: no cover
        if id(code) in self._previous_in_code:
            return None
        if not should_trace_file(code.co_filename):
            return sys.monitoring.DISABLE
        # Skip over frames in e.g. Hypothesis internals, which we don't trace.
        frame = sys._getframe(1).f_back
        while frame is not None and not should_trace_file(frame.f_code.co_filename):
            frame = frame.f_back
        # If the caller was already running when we started tracing, we haven't
        # seen its line and the best we can do is the last line we did see.
        caller = self._previous_location
        if frame is not None and id(frame.f_code) in self._previous_in_code:
            caller = (frame.f_code.co_filename, frame.f_lineno)
        self._previous_in_code[id(code)] = (code, caller)
        sys.monitoring.set_local_events(MONITORING_TOOL_ID, code, LOCAL_EVENTS)
        return None

    def trace_line(
        self, code: types.CodeType, line_number: int
    ) -> object:  # pragma: no cover
        location = (code.co_filename, line_number)
        # A line can have several instructions which fire this event
        if location not in self._lines:
            self._lines.add(location)
            self._branches.add((self._previous_in_code[id(code)][1], location))
            self._previous_in_code[id(code)] = (code, location)
            self._previous_location = location
        return sys.monitoring.DISABLE

    def trace_branch(
        self, code: types.CodeType, source: int, destination: int
    ) -> object:  # pragma: no cover
        destinations = self._jumps.setdefault((id(code), source), set())
        destinations.add(destination)
        if len(destinations) < DIRECTIONS_PER_BRANCH_EVENT:
            return None
        return sys.monitoring.DISABLE

    def __enter__(self) -> "Self":
        self._tried_and_failed_to_trace = False

        if not self._should_trace:
            return self

        if not hasattr(sys, "monitoring"):  # pragma: no cover  # only on Python < 3.12
            sys.settrace(self.trace)
            return self

        try:
            sys.monitoring.use_tool_id(MONITORING_TOOL_ID, "scrutineer")
        except ValueError:  # pragma: no cover
            # another thread may have registered a tool for MONITORING_TOOL_ID
            # since we checked in can_trace; this is a rare race condition.
            self._tried_and_failed_to_trace = True
            return self

        for event, callback_name in MONITORING_EVENTS.items():
            callback = getattr(self, callback_name)
            sys.monitoring.register_callback(MONITORING_TOOL_ID, event, callback)
        sys.monitoring.set_events(MONITORING_TOOL_ID, sys.monitoring.events.PY_START)

        return self

    def __exit__(self, *args, **kwargs):
        if not self._should_trace:
            return

        if not hasattr(sys, "monitoring"):  # pragma: no cover  # only on Python < 3.12
            sys.settrace(None)
            return

        if self._tried_and_failed_to_trace:
            return  # pragma: no cover  # only true after the race in __enter__ above

        # work around free_tool_id not clearing events and callbacks on 3.12 and 3.13.
        # These set_events and register_callback lines can be removed when we drop support
        # for 3.13. See https://github.com/python/cpython/issues/111963.
        sys.monitoring.set_events(MONITORING_TOOL_ID, 0)
        # Clearing our local events also resets everything that we disabled,
        # ready for the next test case.
        for code, _ in self._previous_in_code.values():
            sys.monitoring.set_local_events(MONITORING_TOOL_ID, code, 0)
        for event in MONITORING_EVENTS:
            sys.monitoring.register_callback(MONITORING_TOOL_ID, event, None)

        sys.monitoring.free_tool_id(MONITORING_TOOL_ID)


UNHELPFUL_LOCATIONS = (
    # Note: The list is post-processed, so use plain "/" for separator here.
    # Quite rarely, the first always-failing line is in Pytest's internals.
    "/_pytest/**",
    "/pluggy/_*.py",
    # used by pytest for failure formatting in the terminal.
    # seen: pygments/lexer.py, pygments/formatters/, pygments/filter.py.
    "/pygments/*",
    "/conftest.py",
    # syrupy registers a pytest_assertrepr_compare hook, which only runs when
    # assertions fail — making it appear as always-failing-never-passing.
    "/syrupy/__init__.py",
)


def _glob_to_re(locs: Iterable[str]) -> str:
    """Translate a list of glob patterns to a combined regular expression.
    Only the * and ** wildcards are supported, and patterns including special
    characters will only work by chance."""
    # fnmatch.translate is not an option since its "*" consumes path sep
    return "|".join(
        loc.replace(".", re.escape("."))
        .replace("**", r".+")
        .replace("*", r"[^/]+")
        .replace("/", re.escape(sep))
        + r"\Z"  # right anchored
        for loc in locs
    )


def get_explaining_locations(traces):
    # Traces is a dict[interesting_origin | None, set[frozenset[tuple[str, int]]]]
    # Each trace in the set might later become a Counter instead of frozenset.
    if not traces:
        return {}

    unions = {origin: set().union(*values) for origin, values in traces.items()}
    seen_passing = {None}.union(*unions.pop(None, set()))

    always_failing_never_passing = {
        origin: reduce(set.intersection, [set().union(*v) for v in values])
        - seen_passing
        for origin, values in traces.items()
        if origin is not None
    }

    # Build the observed parts of the control-flow graph for each origin
    cf_graphs = {origin: defaultdict(set) for origin in unions}
    for origin, seen_arcs in unions.items():
        for src, dst in seen_arcs:
            cf_graphs[origin][src].add(dst)
        assert cf_graphs[origin][None], "Expected start node with >=1 successor"

    # For each origin, our explanation is the always_failing_never_passing lines
    # which are reachable from the start node (None) without passing through another
    # AFNP line.  So here's a whatever-first search with early stopping:
    explanations = defaultdict(set)
    for origin in unions:
        queue = {None}
        seen = set()
        while queue:
            assert queue.isdisjoint(seen), f"Intersection: {queue & seen}"
            src = queue.pop()
            seen.add(src)
            if src in always_failing_never_passing[origin]:
                explanations[origin].add(src)
            else:
                queue.update(cf_graphs[origin][src] - seen)

    # The last step is to filter out explanations that we know would be uninformative.
    # When this is the first AFNP location, we conclude that Scrutineer missed the
    # real divergence (earlier in the trace) and drop that unhelpful explanation.
    filter_regex = re.compile(_glob_to_re(UNHELPFUL_LOCATIONS))
    return {
        origin: {
            loc
            for loc in afnp_locs
            if not filter_regex.search(loc[0])
            # In addition to UNHELPFUL_LOCATIONS, we drop all stdlib locations.
            and ModuleLocation.from_path(loc[0]) is not ModuleLocation.STDLIB
        }
        for origin, afnp_locs in explanations.items()
    }


# see e.g. https://docs.python.org/3/library/sysconfig.html#posix-user
# for examples of these path schemes
def _stdlib_dirs():
    return {
        Path(sysconfig.get_path("platstdlib")).resolve(),
        Path(sysconfig.get_path("stdlib")).resolve(),
        # Under Pyodide and other embedded pythons, the stdlib is imported from
        # a zipfile on sys.path, which sysconfig doesn't report.
        *(Path(p) for p in sys.path if p.endswith(".zip")),
    }


STDLIB_DIRS = _stdlib_dirs()
SITE_PACKAGES_DIRS = {
    Path(sysconfig.get_path("purelib")).resolve(),
    Path(sysconfig.get_path("platlib")).resolve(),
}

EXPLANATION_STUB = (
    "Explanation:",
    "    These lines were always and only run by failing test cases:",
)


class ModuleLocation(IntEnum):
    LOCAL = 0
    SITE_PACKAGES = 1
    STDLIB = 2

    @classmethod
    @lru_cache(1024)
    def from_path(cls, path: str) -> "ModuleLocation":
        resolved = Path(path).resolve()
        # site-packages may be a subdir of stdlib or platlib, so it's important to
        # check is_relative_to for this before the stdlib.
        if any(resolved.is_relative_to(p) for p in SITE_PACKAGES_DIRS):
            return cls.SITE_PACKAGES
        if any(resolved.is_relative_to(p) for p in STDLIB_DIRS):
            return cls.STDLIB
        return cls.LOCAL


# show local files first, then site-packages, then stdlib
def _sort_key(path: str, lineno: int) -> tuple[int, str, int]:
    return (ModuleLocation.from_path(path), path, lineno)


def make_report(explanations, *, cap_lines_at=5):
    report = defaultdict(list)
    for origin, locations in explanations.items():
        locations = list(locations)
        locations.sort(key=lambda v: _sort_key(v[0], v[1]))
        report_lines = [f"        {fname}:{lineno}" for fname, lineno in locations]
        if len(report_lines) > cap_lines_at + 1:
            msg = "        (and {} more with settings.verbosity >= verbose)"
            report_lines[cap_lines_at:] = [msg.format(len(report_lines[cap_lines_at:]))]
        if report_lines:  # We might have filtered out every location as uninformative.
            report[origin] = list(EXPLANATION_STUB) + report_lines
    return report


def explanatory_lines(traces, settings):
    if Phase.explain in settings.phases and sys.gettrace() and not traces:
        return defaultdict(list)
    # Return human-readable report lines summarising the traces
    explanations = get_explaining_locations(traces)
    max_lines = 5 if settings.verbosity <= Verbosity.normal else float("inf")
    return make_report(explanations, cap_lines_at=max_lines)


# beware the code below; we're using some heuristics to make a nicer report...


@functools.lru_cache
def _get_git_repo_root() -> Path:
    try:
        where = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            check=True,
            timeout=10,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout.strip()
    except Exception:  # pragma: no cover
        return Path().absolute().parents[-1]
    else:
        return Path(where)


def tractable_coverage_report(trace: Trace) -> dict[str, list[int]]:
    """Report a simple coverage map which is (probably most) of the user's code."""
    coverage: dict = {}
    t = dict(trace)
    for file, line in set(t.keys()).union(t.values()) - {None}:  # type: ignore
        coverage.setdefault(file, set()).add(line)
    stdlib_fragment = f"{os.sep}lib{os.sep}python3.{sys.version_info.minor}{os.sep}"
    return {
        k: sorted(v)
        for k, v in coverage.items()
        if stdlib_fragment not in k
        and (p := Path(k)).is_relative_to(_get_git_repo_root())
        and "site-packages" not in p.parts
    }
