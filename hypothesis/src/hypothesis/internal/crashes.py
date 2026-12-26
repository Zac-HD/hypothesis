# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Recover, replay, and shrink test cases which kill the Python process.

There are two halves to this:

- While a test runs, we log the choices made by the current test case to a small
  memory-mapped file.  If the process dies the file outlives it, and the next run
  moves those choices into the database.
- If the database has such a test case, we run each test case in a forked child
  before running it in this process.  If the child dies, we use its journal to
  replay the choices it made, and then raise ``ProcessCrash`` like any other
  failure - which can therefore be shrunk and reported as usual.
"""

import contextlib
import faulthandler
import itertools
import mmap
import os
import pickle
import signal
import struct
import tempfile
import uuid
import warnings
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import hypothesis
from hypothesis.configuration import storage_directory
from hypothesis.database import _hash, choices_to_bytes
from hypothesis.errors import ProcessCrash
from hypothesis.internal.conjecture.choice import ChoiceT
from hypothesis.internal.conjecture.data import ConjectureData
from hypothesis.reporting import current_reporter, with_reporter

try:
    import fcntl
    import resource
except ImportError:  # Windows, where we can't fork either
    fcntl = None  # type: ignore
    resource = None  # type: ignore

_HEADER = struct.Struct("=Q")
_LOG_SIZE = 1 << 16
_HYPOTHESIS_DIR = os.path.dirname(hypothesis.__file__) + os.sep


class ChoiceLog:
    """The choices made so far by the current test case, in a file which will
    outlive this process.  We hold a lock on that file for as long as we live."""

    def __init__(self, database_key: bytes) -> None:
        assert fcntl is not None
        directory = storage_directory("in-flight")
        directory.create_if_missing()
        self.path = directory.path / f"{_hash(database_key)}-{uuid.uuid4().hex}"
        self._file = self.path.open("x+b")
        fcntl.flock(self._file, fcntl.LOCK_EX)
        self._file.truncate(_LOG_SIZE)
        self._map = mmap.mmap(self._file.fileno(), _LOG_SIZE)
        self._size = 0

    @classmethod
    def create(cls, database_key: bytes) -> "ChoiceLog | None":
        if fcntl is None:  # pragma: no cover
            return None
        try:
            return cls(database_key)
        except OSError:  # pragma: no cover  # e.g. a read-only filesystem
            return None

    def append(self, choice: ChoiceT) -> None:
        # If we run out of space, the log is just a prefix of the choices.
        buf = choices_to_bytes([choice])
        start = _HEADER.size + self._size
        if start + len(buf) <= _LOG_SIZE:
            self._map[start : start + len(buf)] = buf
            self._size += len(buf)
            # Update the header last, so that the log is always valid.
            _HEADER.pack_into(self._map, 0, self._size)

    def clear(self) -> None:
        self._size = 0
        _HEADER.pack_into(self._map, 0, 0)

    def close(self) -> None:
        self._map.close()
        self.path.unlink(missing_ok=True)
        self._file.close()


def recover_choices(database_key: bytes) -> Iterator[bytes]:
    """Yield, and forget, the serialized choices of each test case which was running
    when its process died."""
    if fcntl is None:  # pragma: no cover
        return
    directory: Path = storage_directory("in-flight", intent_to_write=False).path
    for path in directory.glob(f"{_hash(database_key)}-*"):
        with contextlib.suppress(OSError), path.open("rb") as f:
            # Raises if the process which is writing to this file is still alive
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            content = f.read()
            path.unlink()
            if len(content) >= _HEADER.size:
                (size,) = _HEADER.unpack_from(content)
                if size:
                    yield content[_HEADER.size : _HEADER.size + size]


class _Journal:
    def __init__(self, fd: int) -> None:
        self.fd = fd

    def write(self, *record: Any) -> None:
        os.write(self.fd, pickle.dumps(record))


class _JournalledData(ConjectureData):
    _journal: _Journal

    def _draw(self, choice_type, constraints, *, observe, forced):
        value = super()._draw(choice_type, constraints, observe=observe, forced=forced)
        if observe:
            self._journal.write("draw", choice_type, constraints, forced, value)
        return value

    def start_span(self, label: int) -> None:
        super().start_span(label)
        self._journal.write("start_span", label)

    def stop_span(self, *, discard: bool = False) -> None:
        super().stop_span(discard=discard)
        self._journal.write("stop_span", discard)

    @contextlib.contextmanager
    def track_arg_span(self):
        with super().track_arg_span() as span_index:
            yield span_index
        self._journal.write("arg_span", span_index)


def _run_child(
    run: Callable[[ConjectureData], Any],
    data: ConjectureData,
    journal: _Journal,
    traceback_fd: int,
) -> None:  # pragma: no cover  # we exit without saving coverage data
    # Each attempt to shrink a crash would otherwise print a traceback, and could
    # dump core.
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    assert resource is not None
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    faulthandler.enable(file=traceback_fd, all_threads=False)

    data.__class__ = _JournalledData
    data._journal = journal  # type: ignore
    with with_reporter(lambda text: journal.write("report", text)):
        try:
            run(data)
        except BaseException:
            pass  # our parent will see this for itself
    journal.write("done")


def _replay_journal(data: ConjectureData, records: Sequence[tuple[Any, ...]]) -> None:
    data.prefix = tuple(value for kind, *_, value in records if kind == "draw")
    for kind, *args in records:
        if kind == "draw":
            choice_type, constraints, forced, _ = args
            data._draw(choice_type, constraints, observe=True, forced=forced)
        elif kind == "start_span":
            data.start_span(*args)
        elif kind == "stop_span":
            data.stop_span(discard=args[0])
        elif kind == "arg_span":
            data.arg_spans.add(*args)
        else:
            assert kind == "report"
            current_reporter()(*args)


def check_for_crash(run: Callable[[ConjectureData], Any], data: ConjectureData) -> None:
    """Call ``run(data)`` in a forked child, and raise ``ProcessCrash`` if it dies."""
    __tracebackhide__ = True
    with tempfile.TemporaryFile() as journal, tempfile.TemporaryFile() as traceback:
        with warnings.catch_warnings():
            # Forking a multi-threaded process might deadlock the child, but it's
            # this or let the test kill us.
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        if pid == 0:  # pragma: no cover
            try:
                _run_child(run, data, _Journal(journal.fileno()), traceback.fileno())
            finally:
                os._exit(0)

        try:
            _, status = os.waitpid(pid, 0)
        except BaseException:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            raise

        records = []
        journal.seek(0)
        with contextlib.suppress(EOFError, pickle.UnpicklingError):
            while True:
                records.append(pickle.load(journal))
        if records and records[-1] == ("done",):
            return

        traceback.seek(0)
        # The most recent call is first, so we stop at the frames which called the
        # user's code.
        lines = traceback.read().decode(errors="replace").splitlines()
        details = "\n".join(
            itertools.takewhile(lambda line: _HYPOTHESIS_DIR not in line, lines)
        ).strip()

    _replay_journal(data, records)
    if os.WIFSIGNALED(status):
        reason = f"was killed by {signal.Signals(os.WTERMSIG(status)).name}"
    else:
        reason = f"exited with status {os.WEXITSTATUS(status)}"
    raise ProcessCrash(
        f"The Python process {reason} while running this test case"
        + (f"\n\n{details}" if details else "")
    )
