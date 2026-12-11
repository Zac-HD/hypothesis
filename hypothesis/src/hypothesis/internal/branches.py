# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Fast collection of the set of branches taken by each test case.

This is what ``ObservabilityConfig(coverage=Coverage.BRANCHES)`` asks for, and
is designed for consumers which want coverage for every test case, such as a
fuzzer, rather than for reporting.

The cost that matters is the cost per *execution* of a branch, because a test
case can run the same loop a million times. We keep that low in three ways:

1. Branch events are only enabled, with ``sys.monitoring.set_local_events``,
   for code objects in files which we want to trace. Hypothesis itself, the
   standard library, and the test runner never call back into Python at all.
   We learn about each code object from a ``PY_START`` event, which we then
   disable for that code object, forever.

2. From Python 3.14 we can disable the two directions of a branch separately.
   When a branch is taken for the second time in a test case, we disable that
   event, so a hot loop costs two callbacks per branch rather than one per
   iteration. Before the next test case, we re-enable the events for exactly
   the code objects where we disabled something, by turning their local events
   off and on again. Unlike ``sys.monitoring.restart_events()``, that doesn't
   affect any other tool, such as coverage.py.

3. The callback itself does two dictionary lookups and a set insertion. Each
   branch is resolved to source positions once, and interned, so that sets of
   branches hash and compare by identity.

On Python 3.12 and 3.13 only the combined ``BRANCH`` event exists, and disabling
it would lose the other direction, so there we get (1) and (3) but not (2).
Before 3.12 we fall back to ``sys.settrace`` and record transitions between
lines, without columns.
"""

import atexit
import os
import sys
import threading
import types
import weakref
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple, Self

from hypothesis.internal.escalation import belongs_to, is_hypothesis_file


class Location(NamedTuple):
    filename: str
    line: int
    # None before Python 3.12, where we only know which line we are on
    column: int | None


# Branch.make interns branches, so they can be hashed and compared by identity.
# Hashing nested tuples would otherwise dominate the cost of tracing.
@dataclass(frozen=True, eq=False, slots=True)
class Branch:
    start: Location
    end: Location

    @staticmethod
    def make(start: Location, end: Location) -> "Branch":
        start_file = start.filename
        start_key = (start.line, start.column)
        end_file = end.filename
        end_key = (end.line, end.column)
        try:
            return _BRANCH_CACHE[start_file, end_file][start_key][end_key]
        except KeyError:
            # setdefault, so that racing threads all get the same instance.
            return (
                _BRANCH_CACHE.setdefault((start_file, end_file), {})
                .setdefault(start_key, {})
                .setdefault(end_key, Branch(start, end))
            )

    def __str__(self) -> str:
        location1 = f"{self.start[1]}:{self.start[2]}"
        location2 = f"{self.end[1]}:{self.end[2]}"
        if self.start[0] == self.end[0]:
            return f"{self.start[0]}:{location1}::{location2}"
        return f"{self.start[0]}:{location1}::{self.end[0]}:{location2}"

    def __repr__(self) -> str:
        return self.__str__()


_BRANCH_CACHE: dict[
    tuple[str, str],
    dict[tuple[int, int | None], dict[tuple[int, int | None], Branch]],
] = {}

stdlib_path = Path(os.__file__).parent
# We don't want coverage of the machinery which is running the tests. These are
# looked up in sys.modules rather than imported, because none are required.
_TEST_RUNNER_PACKAGES = (
    "_pytest",
    "execnet",
    "pluggy",
    "pytest",
    "sortedcontainers",
    "watchdog",
    "xdist",
)


def is_stdlib_file(fname: str) -> bool:
    # Outside of a virtualenv, site-packages is inside the stdlib's directory.
    path = Path(fname)
    return path.is_relative_to(stdlib_path) and not path.is_relative_to(
        stdlib_path / "site-packages"
    )


@cache
def should_trace(fname: str) -> bool:
    if (
        is_hypothesis_file(fname)
        # code generated at runtime, such as by dataclasses or <frozen posixpath>
        or (fname.startswith("<") and fname.endswith(">"))
        or is_stdlib_file(fname)
    ):
        return False
    return not any(
        name in sys.modules and belongs_to(sys.modules[name])(fname)
        for name in _TEST_RUNNER_PACKAGES
    )


# id(code): {source_offset: {dest_offset: branch}}. Code objects are slow to hash.
_BRANCHES_BY_OFFSET: dict[int, dict[int, dict[int, Branch]]] = {}


def _resolve_branch(
    code: types.CodeType, source_offset: int, dest_offset: int
) -> Branch | None:
    """Find and cache the branch between two offsets, or None if it has no position."""
    positions = list(code.co_positions())
    s_line, _, s_column, _ = positions[source_offset // 2]
    d_line, _, d_column, _ = positions[dest_offset // 2]
    # This happens for some compiler-generated jumps, and for every jump under
    # -X no_debug_ranges.
    if s_line is None or d_line is None or s_column is None or d_column is None:
        return None

    branch = Branch.make(
        Location(code.co_filename, s_line, s_column),
        Location(code.co_filename, d_line, d_column),
    )
    if id(code) not in _BRANCHES_BY_OFFSET:
        _BRANCHES_BY_OFFSET[id(code)] = defaultdict(dict)
        weakref.finalize(code, _BRANCHES_BY_OFFSET.pop, id(code), None)
    _BRANCHES_BY_OFFSET[id(code)][source_offset][dest_offset] = branch
    return branch


# tool_id = 1 is designated for coverage, but we choose a non-reserved id so we
# can co-exist with coverage tools, and with scrutineer's tool_id = 3.
TOOL_ID = 4
TOOL_NAME = "hypothesis-branches"

HAS_MONITORING = hasattr(sys, "monitoring")
# Whether we can disable one direction of a branch without losing the other.
CAN_DISABLE_BRANCHES = HAS_MONITORING and hasattr(sys.monitoring.events, "BRANCH_LEFT")
if CAN_DISABLE_BRANCHES:
    _BRANCH_EVENTS = (
        sys.monitoring.events.BRANCH_LEFT,
        sys.monitoring.events.BRANCH_RIGHT,
    )
elif HAS_MONITORING:  # pragma: no cover  # Python 3.12 and 3.13
    _BRANCH_EVENTS = (sys.monitoring.events.BRANCH,)
else:  # pragma: no cover  # Python 3.11
    _BRANCH_EVENTS = ()
_LOCAL_EVENTS = sum(_BRANCH_EVENTS)

# The set that the tracer which is currently running collects into, if any.
_collecting: set[Branch] | None = None
# Code objects where we have disabled a branch event since we last re-enabled them.
_disabled_in: set[types.CodeType] = set()
_installed = False
_install_lock = threading.Lock()


def _on_py_start(code: types.CodeType, instruction_offset: int) -> object:
    if should_trace(code.co_filename):
        sys.monitoring.set_local_events(TOOL_ID, code, _LOCAL_EVENTS)
    # Either way, we never need to hear about this code object again.
    return sys.monitoring.DISABLE


def _on_branch(code: types.CodeType, source_offset: int, dest_offset: int) -> object:
    collecting = _collecting
    if collecting is None:
        _disabled_in.add(code)
        return sys.monitoring.DISABLE
    try:
        branch = _BRANCHES_BY_OFFSET[id(code)][source_offset][dest_offset]
    except KeyError:
        if (branch := _resolve_branch(code, source_offset, dest_offset)) is None:
            return sys.monitoring.DISABLE
    if branch in collecting:
        # The second time in this test case, so it's worth paying to re-enable
        # this event before the next test case, to not hear about it until then.
        _disabled_in.add(code)
        return sys.monitoring.DISABLE
    collecting.add(branch)
    return None


def _on_combined_branch(
    code: types.CodeType, source_offset: int, dest_offset: int
) -> object:
    # On Python 3.12 and 3.13, where disabling this would lose the other direction.
    if (collecting := _collecting) is None:
        return None
    try:
        collecting.add(_BRANCHES_BY_OFFSET[id(code)][source_offset][dest_offset])
    except KeyError:
        if (branch := _resolve_branch(code, source_offset, dest_offset)) is None:
            return sys.monitoring.DISABLE
        collecting.add(branch)
    return None


def _install() -> bool:
    """Register our callbacks, for the rest of the process. Returns False if
    another tool is using our id."""
    global _installed
    with _install_lock:
        if _installed:
            return True
        if sys.monitoring.get_tool(TOOL_ID) is not None:
            return False
        sys.monitoring.use_tool_id(TOOL_ID, TOOL_NAME)
        sys.monitoring.register_callback(
            TOOL_ID, sys.monitoring.events.PY_START, _on_py_start
        )
        callback = _on_branch if CAN_DISABLE_BRANCHES else _on_combined_branch
        for event in _BRANCH_EVENTS:
            sys.monitoring.register_callback(TOOL_ID, event, callback)
        sys.monitoring.set_events(TOOL_ID, sys.monitoring.events.PY_START)
        atexit.register(_uninstall)
        _installed = True
        return True


def _uninstall() -> None:
    # Otherwise we'd be called for code which runs while the interpreter shuts
    # down, after the globals which we use have been cleared.
    sys.monitoring.set_events(TOOL_ID, 0)
    for event in (sys.monitoring.events.PY_START, *_BRANCH_EVENTS):
        sys.monitoring.register_callback(TOOL_ID, event, None)


def _reenable_branches() -> None:
    for code in _disabled_in:
        sys.monitoring.set_local_events(TOOL_ID, code, 0)
        sys.monitoring.set_local_events(TOOL_ID, code, _LOCAL_EVENTS)
    _disabled_in.clear()


class BranchTracer:
    """Collects the set of branches taken while it is entered.

    The context manager can be reused; each use resets ``.branches``. Tracers
    do not nest: an inner one takes over until it exits.
    """

    __slots__ = ("_enabled", "_outer", "_previous_trace", "branches", "last")

    def __init__(self, *, enabled: bool = True) -> None:
        self._enabled = enabled
        self.branches: set[Branch] = set()
        self.last: Location | None = None

    def _trace_lines(self, frame: Any, event: str, arg: Any) -> Any:
        fname = frame.f_code.co_filename
        if not should_trace(fname):
            return None  # turns off line events for this frame
        if event == "line":
            this = Location(fname, frame.f_lineno, None)
            if self.last is not None:
                self.branches.add(Branch.make(self.last, this))
            self.last = this
        return self._trace_lines

    def __enter__(self) -> Self:
        global _collecting
        self.branches = set()
        self.last = None
        if not self._enabled:
            return self

        if not HAS_MONITORING:
            self._previous_trace = sys.gettrace()
            sys.settrace(self._trace_lines)
            return self

        if not _install():
            self._enabled = False
            return self
        _reenable_branches()
        self._outer = _collecting
        _collecting = self.branches
        return self

    def __exit__(self, *args: object) -> None:
        global _collecting
        if not self._enabled:
            return
        if not HAS_MONITORING:
            sys.settrace(self._previous_trace)
            return
        _collecting = self._outer
