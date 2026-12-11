# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Everything Hypothesis learns by watching the code under test run.

There are three consumers, and each test case asks for what it needs:

* ``branches``: the set of branches taken, for consumers which want coverage of
  every test case, such as a fuzzer. This is what
  ``ObservabilityConfig(coverage=Coverage.BRANCHES)`` asks for.
* ``lines``: the set of lines run, for the coverage in observability reports.
* ``arcs``: every transition from one line to the next, for the explain phase.

On Python 3.12 and later all three share one ``sys.monitoring`` tool, which we
register the first time anything is traced and keep until the process exits, so
that starting and stopping a tracer costs almost nothing.

**Branches.** The cost that matters is the cost per *execution* of a branch,
because a test case can run the same loop a million times. We keep that low in
three ways:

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

**Lines.** A set of lines loses nothing if we hear about each line once, so we
use local ``LINE`` events with the same disable-and-re-enable trick as (2), for
just the files which we would report.

**Arcs.** The explain phase needs every transition, in order, including through
code which was already running when we started, so here accuracy wins: we turn
on ``LINE`` events globally and disable nothing in the files we report on. They
stay on from the first test case which asks for arcs until one which doesn't,
or until `stop_line_events` at the end of the test, because turning global
events on and off is what makes this expensive.

Before Python 3.12 we fall back to ``sys.settrace`` for all three, and record
branches as transitions between lines, without columns.
"""

import atexit
import os
import subprocess
import sys
import threading
import types
import weakref
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple, Self, TypeAlias

from hypothesis.internal.compat import PYPY
from hypothesis.internal.escalation import belongs_to, is_hypothesis_file

# A line, and a transition between lines. The first arc of a trace starts at None.
Line: TypeAlias = tuple[str, int]
Arc: TypeAlias = tuple[Line | None, Line]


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
def should_trace_lines(fname: str) -> bool:
    # The explain phase follows control flow through everything but Hypothesis
    # and code generated at runtime, e.g. by compile("def ...", "<string>", "exec")
    return not (is_hypothesis_file(fname) or fname.startswith("<"))


@cache
def _git_repo_root() -> Path:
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


@cache
def should_report_lines(fname: str) -> bool:
    """Whether to include this file in the coverage of an observability report,
    which is (probably most) of the user's code."""
    stdlib_fragment = f"{os.sep}lib{os.sep}python3.{sys.version_info.minor}{os.sep}"
    return (
        should_trace_lines(fname)
        and stdlib_fragment not in fname
        and (path := Path(fname)).is_relative_to(_git_repo_root())
        and "site-packages" not in path.parts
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
# can co-exist with coverage tools.
TOOL_ID = 3
TOOL_NAME = "hypothesis"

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
_BRANCH_EVENT_SET = sum(_BRANCH_EVENTS)

# What the tracer which is currently running collects, if anything.
_collecting: set[Branch] | None = None
_collecting_lines: set[Line] | None = None
_collecting_arcs: "Tracer | None" = None
# The thread which is tracing, and how many tracers it has entered.
_owner: int | None = None
_depth = 0
# Whether LINE events are on for all code, as they are while we collect arcs.
_global_lines = False
# Whether the tracer which entered last wanted branches, and the set of lines:
# that is, which local events we give to each code object we hear about.
_local_branches = False
_local_lines = False
# Code objects where we have disabled an event since we last re-enabled them,
# by id because code objects are slow to hash.
_disabled_in: dict[int, types.CodeType] = {}
_installed = False
_lock = threading.Lock()


def _local_events(fname: str) -> int:
    events = _BRANCH_EVENT_SET if _local_branches and should_trace(fname) else 0
    if _local_lines and should_report_lines(fname):
        events |= sys.monitoring.events.LINE
    return events


def _on_py_start(code: types.CodeType, instruction_offset: int) -> object:
    if events := _local_events(code.co_filename):
        sys.monitoring.set_local_events(TOOL_ID, code, events)
    # Either way, we never need to hear about this code object again.
    return sys.monitoring.DISABLE


def _on_branch(code: types.CodeType, source_offset: int, dest_offset: int) -> object:
    collecting = _collecting
    if collecting is None:
        _disabled_in[id(code)] = code
        return sys.monitoring.DISABLE
    try:
        branch = _BRANCHES_BY_OFFSET[id(code)][source_offset][dest_offset]
    except KeyError:
        if (branch := _resolve_branch(code, source_offset, dest_offset)) is None:
            return sys.monitoring.DISABLE
    if branch in collecting:
        # The second time in this test case, so it's worth paying to re-enable
        # this event before the next test case, to not hear about it until then.
        _disabled_in[id(code)] = code
        return sys.monitoring.DISABLE
    collecting.add(branch)
    return None


def _on_combined_branch(
    code: types.CodeType, source_offset: int, dest_offset: int
) -> object:
    # On Python 3.12 and 3.13, where disabling this would lose the other direction.
    if (collecting := _collecting) is None:
        if _local_branches:
            # Between test cases, where one callback is cheaper than
            # re-enabling every branch in this code object.
            return None
        _disabled_in[id(code)] = code
        return sys.monitoring.DISABLE
    try:
        collecting.add(_BRANCHES_BY_OFFSET[id(code)][source_offset][dest_offset])
    except KeyError:
        if (branch := _resolve_branch(code, source_offset, dest_offset)) is None:
            return sys.monitoring.DISABLE
        collecting.add(branch)
    return None


def _on_line(code: types.CodeType, line_number: int) -> object:
    fname = code.co_filename
    if not should_trace_lines(fname):
        return sys.monitoring.DISABLE
    if (tracer := _collecting_arcs) is not None:
        location = (fname, line_number)
        tracer._arcs.add((tracer._previous, location))
        tracer._previous = location
        return None
    if _global_lines:
        # Between the test cases of a test which is being explained. Disabling
        # this would lose it from the next test case.
        return None
    if (lines := _collecting_lines) is not None:
        lines.add((fname, line_number))
    _disabled_in[id(code)] = code
    return sys.monitoring.DISABLE


def _install() -> bool:
    """Register our callbacks, for the rest of the process. Returns False if
    another tool is using our id."""
    global _installed
    if _installed:
        return True
    if sys.monitoring.get_tool(TOOL_ID) is not None:
        return False
    sys.monitoring.use_tool_id(TOOL_ID, TOOL_NAME)
    events = sys.monitoring.events
    sys.monitoring.register_callback(TOOL_ID, events.PY_START, _on_py_start)
    sys.monitoring.register_callback(TOOL_ID, events.LINE, _on_line)
    callback = _on_branch if CAN_DISABLE_BRANCHES else _on_combined_branch
    for event in _BRANCH_EVENTS:
        sys.monitoring.register_callback(TOOL_ID, event, callback)
    sys.monitoring.set_events(TOOL_ID, events.PY_START)
    atexit.register(uninstall)
    _installed = True
    return True


def uninstall() -> None:
    """Give up our tool id, until the next tracer wants it.

    We do this when the interpreter exits, because otherwise we'd be called for
    code which runs after the globals which we use have been cleared.
    """
    global _installed, _global_lines, _local_branches, _local_lines
    with _lock:
        if not _installed:
            return
        events = sys.monitoring.events
        sys.monitoring.set_events(TOOL_ID, 0)
        for event in (events.PY_START, events.LINE, *_BRANCH_EVENTS):
            sys.monitoring.register_callback(TOOL_ID, event, None)
        # free_tool_id leaves local events in place on Python 3.12 and 3.13, so
        # we take them off the code objects we know about.
        while _disabled_in:
            sys.monitoring.set_local_events(TOOL_ID, _disabled_in.popitem()[1], 0)
        sys.monitoring.free_tool_id(TOOL_ID)
        atexit.unregister(uninstall)
        _installed = _global_lines = _local_branches = _local_lines = False


def _reenable() -> None:
    # Another thread might add to this while we work through it.
    while _disabled_in:
        _, code = _disabled_in.popitem()
        sys.monitoring.set_local_events(TOOL_ID, code, 0)
        sys.monitoring.set_local_events(TOOL_ID, code, _local_events(code.co_filename))


def _set_global_lines(enabled: bool) -> None:
    global _global_lines
    if enabled == _global_lines:
        return
    events = sys.monitoring.events
    if enabled:
        # While LINE is on globally, toggling local events re-enables nothing.
        _reenable()
    sys.monitoring.set_events(
        TOOL_ID, events.PY_START | (events.LINE if enabled else 0)
    )
    _global_lines = enabled


def stop_line_events() -> None:
    """Stop listening for the lines of all code, if we are.

    We'd also stop at the next test case which doesn't ask for arcs, but that
    might be a long time coming.
    """
    with _lock:
        if _installed and _collecting_arcs is None:
            _set_global_lines(False)


def _set_local_events(*, branches: bool, lines: bool) -> None:
    global _local_branches, _local_lines
    if (branches and not _local_branches) or (lines and not _local_lines):
        if lines:
            # Finding this runs a subprocess, which we shouldn't do in a callback.
            _git_repo_root()
        # We have told PY_START never to call us again for any code which has
        # run so far, and need to hear about all of it once more. This affects
        # other tools, but only happens when one tracer wants something which
        # the one before it didn't: not between the test cases of a test.
        # Going the other way, each code object loses its unwanted events the
        # next time that one of them reaches us.
        sys.monitoring.restart_events()
    _local_branches = branches
    _local_lines = lines


class Tracer:
    """Collects what was asked for while it is entered.

    ``.branches`` is the set of `Branch` taken, ``.lines`` the set of lines run
    in any file we would report, and ``.arcs`` the transitions between those
    lines in order.

    The context manager can be reused; each use starts afresh. Only one thread
    traces at a time, and a tracer entered while another thread is tracing
    collects nothing.

    A tracer entered inside another on the same thread takes over collecting
    whatever it also wants, until it exits, with one exception: the outer
    tracer keeps the lines and arcs, and the inner one gets none, so that a
    test which calls another test is explained by everything it ran.
    """

    __slots__ = (
        "_active",
        "_arcs",
        "_collects_lines",
        "_lines",
        "_outer",
        "_previous",
        "_previous_trace",
        "_want_arcs",
        "_want_branches",
        "_want_lines",
        "branches",
        "last",
    )

    def __init__(
        self, *, arcs: bool = False, lines: bool = False, branches: bool = False
    ) -> None:
        self._want_arcs = arcs
        self._want_lines = lines
        self._want_branches = branches
        self._active = self._collects_lines = False
        self._reset()

    def _reset(self) -> None:
        self.branches: set[Branch] = set()
        self._arcs: set[Arc] = set()
        self._lines: set[Line] = set()
        self._previous: Line | None = None
        self.last: Location | None = None

    @staticmethod
    def can_trace() -> bool:
        if PYPY:
            return False
        if HAS_MONITORING:
            return _installed or sys.monitoring.get_tool(TOOL_ID) is None
        return sys.gettrace() is None  # pragma: no cover  # only on Python < 3.12

    @property
    def arcs(self) -> frozenset[Arc]:
        return frozenset(self._arcs)

    @property
    def lines(self) -> set[Line]:
        return self._lines | {
            line for arc in self._arcs for line in arc if line is not None
        }

    def _trace(
        self, frame: Any, event: str, arg: Any
    ) -> Any:  # pragma: no cover  # only on Python < 3.12
        try:
            fname = frame.f_code.co_filename
            if event == "call":
                if self._collects_lines or should_trace(fname):
                    return self._trace
                return None  # turns off line events for this frame
            if event == "line":
                if self._collects_lines and should_trace_lines(fname):
                    location = (fname, frame.f_lineno)
                    self._arcs.add((self._previous, location))
                    self._previous = location
                if self._want_branches and should_trace(fname):
                    this = Location(fname, frame.f_lineno, None)
                    if self.last is not None:
                        self.branches.add(Branch.make(self.last, this))
                    self.last = this
        except RecursionError:
            pass
        return None

    def __enter__(self) -> Self:
        global _collecting, _collecting_lines, _collecting_arcs, _owner, _depth
        self._reset()
        self._active = self._collects_lines = False
        lines = self._want_arcs or self._want_lines
        if not (lines or self._want_branches) or PYPY:
            return self

        if not HAS_MONITORING:  # pragma: no cover  # only on Python < 3.12
            self._previous_trace = sys.gettrace()
            # We only follow lines if nothing else, such as a debugger, is.
            self._collects_lines = lines and self._previous_trace is None
            if self._collects_lines or self._want_branches:
                sys.settrace(self._trace)
                self._active = True
            return self

        me = threading.get_ident()
        with _lock:
            lines = lines and _collecting_lines is None and _collecting_arcs is None
            if (
                not (lines or self._want_branches)
                or _owner not in (None, me)
                or not _install()
            ):
                return self
            _owner = me
            _depth += 1
            self._active = True
            self._collects_lines = lines
            self._outer = (_collecting, _collecting_lines, _collecting_arcs)

            if _collecting_lines is None and _collecting_arcs is None:
                _set_global_lines(self._want_arcs)
            # including what any tracer outside this one will want afterwards
            _set_local_events(
                branches=self._want_branches or _collecting is not None,
                lines=_collecting_lines is not None or (lines and not self._want_arcs),
            )
            _reenable()
            if self._want_branches:
                _collecting = self.branches
            if lines and self._want_arcs:
                _collecting_arcs = self
            elif lines:
                _collecting_lines = self._lines
        return self

    def __exit__(self, *args: object) -> None:
        global _collecting, _collecting_lines, _collecting_arcs, _owner, _depth
        if not self._active:
            return
        self._active = False
        if not HAS_MONITORING:  # pragma: no cover  # only on Python < 3.12
            sys.settrace(self._previous_trace)
            return
        with _lock:
            _collecting, _collecting_lines, _collecting_arcs = self._outer
            if self._want_branches and _collecting is not None:
                # so that it hears again about any that we disabled
                _reenable()
            _depth -= 1
            if _depth == 0:
                _owner = None


class BranchTracer(Tracer):
    """A `Tracer` which only collects branches."""

    __slots__ = ()

    def __init__(self, *, enabled: bool = True) -> None:
        super().__init__(branches=enabled)
