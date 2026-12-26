# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Help to explain flaky tests, by noticing changes to state outside the test.

We take a cheap snapshot when Hypothesis starts running a test, and only compare it
to the current state if the test turns out to be flaky.
"""

import decimal
import locale
import logging
import os
import sys
import threading
import time
import warnings
from collections import deque
from collections.abc import Callable
from functools import lru_cache
from typing import Any

from hypothesis.internal.compat import add_note

_ABSENT = object()
_CONTAINERS = (dict, list, set, bytearray, deque)
_VALUES = (bool, int, float, complex, str, bytes, type(None))
_LRU_CACHE = type(lru_cache(lambda: None))
_MAX_CHANGES = 10


class _Contents:
    """The size of a container which can be modified in place, and which keys or items
    it had if there were only a few of them.

    We use ids because it isn't safe to compare or hash arbitrary objects, and
    because holding references could itself change how the test behaves.
    """

    def __init__(self, obj: Any) -> None:
        self.kind = type(obj).__name__
        self.size = len(obj)
        self.ids: tuple[int, ...] = ()
        if self.size <= 100 and not isinstance(obj, bytearray):
            items = [*obj, *obj.values()] if isinstance(obj, dict) else obj
            self.ids = tuple(map(id, items))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Contents) and vars(self) == vars(other)

    __hash__ = None  # type: ignore

    def __repr__(self) -> str:
        return f"{self.kind} of length {self.size}"


class _Identity:
    """An object which we can only tell has been replaced by another."""

    def __init__(self, obj: object) -> None:
        self.id = id(obj)
        self.kind = type(obj).__name__

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Identity) and self.id == other.id

    __hash__ = None  # type: ignore

    def __repr__(self) -> str:
        return f"{self.kind} object"


def _summarize(obj: Any) -> Any:
    if type(obj) in _VALUES:
        return obj
    if type(obj) in _CONTAINERS:
        return _Contents(obj)
    return _Identity(obj)


def _call(f: Callable[[], Any]) -> Any:
    try:
        return f()
    except Exception:  # e.g. the current directory was deleted
        return None


def _process_state() -> dict[str, Any]:
    state = {
        "os.getcwd()": _call(os.getcwd),
        "sys.path": _Contents(sys.path),
        "sys.getrecursionlimit()": sys.getrecursionlimit(),
        "the current locale": _call(lambda: locale.setlocale(locale.LC_ALL)),
        "time.tzname": time.tzname,
        "warnings.filters": _Contents(warnings.filters),
        "logging.root.level": logging.root.level,
        "logging.root.handlers": _Contents(logging.root.handlers),
        "threading.active_count()": threading.active_count(),
        "decimal.getcontext()": repr(decimal.getcontext()),
    }
    return state | {f"os.environ[{k!r}]": v for k, v in os.environ.items()}


class StateSnapshot:
    def __init__(self, test: Any, runner: object) -> None:
        self._test = test
        self._runner = runner
        self._before = self._capture()

    def _capture(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        test = getattr(self._test, "__func__", self._test)
        for name, obj in getattr(test, "__globals__", {}).items():
            if not name.startswith(("__", "@")):  # e.g. pytest's own variables
                self._add(state, name, obj)
        closure = getattr(test, "__closure__", None) or ()
        names = getattr(getattr(test, "__code__", None), "co_freevars", ())
        for name, cell in zip(names, closure, strict=False):
            try:
                self._add(state, name, cell.cell_contents)
            except ValueError:  # pragma: no cover  # the cell is empty
                pass
        for name, obj in getattr(self._runner, "__dict__", {}).items():
            self._add(state, f"self.{name}", obj)
        # Most likely explanations first, in case there are too many to show
        return state | _process_state()

    @staticmethod
    def _add(state: dict[str, Any], name: str, obj: Any) -> None:
        state[name] = _summarize(obj)
        if isinstance(obj, _LRU_CACHE):
            state[f"{name}.cache_info()"] = obj.cache_info()

    def explain(self, err: BaseException) -> None:
        """Add a note to ``err`` if any state has changed since this snapshot."""
        after = self._capture()
        changes = []
        for name in self._before | after:
            old = self._before.get(name, _ABSENT)
            new = after.get(name, _ABSENT)
            if old == new:
                continue
            if old is _ABSENT:
                changes.append(f"{name} was added")
            elif new is _ABSENT:
                changes.append(f"{name} was removed")
            elif name.startswith("os.environ") or repr(old) == repr(new):
                # Environment variables could be secret, so we don't show them
                changes.append(f"{name} was changed")
            else:
                changes.append(f"{name} changed from {old!r:.100} to {new!r:.100}")
        if len(changes) > _MAX_CHANGES:
            changes[_MAX_CHANGES:] = [f"... and {len(changes) - _MAX_CHANGES} others"]
        if changes:
            add_note(
                err,
                "This state changed while Hypothesis was running the test, which "
                "might be why it's flaky:\n"
                + "\n".join(f"  - {change}" for change in changes),
            )
