# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import dataclasses
import json
import time
from collections import Counter
from itertools import cycle
from pathlib import Path
from unittest.mock import Mock

import pytest

from hypothesis import assume, event, given, strategies as st, target
from hypothesis.database import DirectoryBasedExampleDatabase, InMemoryExampleDatabase
from hypothesis.extra.hypofuzz import hypofuzz
from hypothesis.extra.hypofuzz.database import (
    HypofuzzDatabase,
    InputSource,
    SourceCounts,
    WorkerCounts,
    test_keys_key,
)
from hypothesis.extra.hypofuzz.database.database import behavior_counts_key
from hypothesis.extra.hypofuzz.hypofuzz import PROGRESS_EXPIRY, _git_root
from hypothesis.extra.hypofuzz.provider import QueuePriority
from hypothesis.extra.hypofuzz.utils import environment
from hypothesis.internal.branches import Branch, Location

from tests.hypofuzz.common import fuzz, fuzz_target, setup_test_code, wait_for

BLACKBOX, MUTATION = InputSource
KEY = b"k" * 48


def branch(filename, line, *, end_filename=None, column=0):
    return Branch.make(
        Location(filename, line, column),
        Location(end_filename or filename, line + 1, column),
    )


def worker_counts(counts=None, *, repository=None, **kwargs):
    return WorkerCounts.from_counts(
        counts or {BLACKBOX: SourceCounts(1, Counter(["event:a"]))},
        repository=repository,
        **{
            "worker_uuid": "a",
            "nodeid": "test_a",
            "timestamp": time.time(),
            "code_version": "v1",
            "environment": "here",
            **kwargs,
        },
    )


@pytest.fixture
def db():
    return HypofuzzDatabase(InMemoryExampleDatabase())


def fetch_merged(db, key=KEY):
    return db.behavior_counts.fetch_merged(key, code_version="v1", environment="here")


def test_counts_only_the_original_execution_of_each_input(monkeypatch):
    calls = []

    @given(st.integers())
    def f(n):
        calls.append(n)
        event(str(n))

    target = fuzz_target(f)
    provider = target.provider
    # so that every input is executed again
    monkeypatch.setattr(
        provider,
        "_should_save_rolling_observation",
        lambda priority: priority is None,
    )
    monkeypatch.setattr(
        provider, "_choose_source", Mock(side_effect=cycle([BLACKBOX, MUTATION]))
    )
    states = []
    before_test_case = provider.before_test_case

    # A branch in here would be a behavior, and make every input look unstable.
    def record_state():
        before_test_case()
        states.append(provider._state)

    monkeypatch.setattr(provider, "before_test_case", record_state)
    for _ in range(200):
        target.run_one()

    generated = [
        MUTATION if state.choices else BLACKBOX
        for state in states
        if state.priority is None
    ]
    counts = provider.source_counts
    assert len(calls) == 200
    # Including the first, though there was nothing to mutate and it is always new.
    assert generated[0] is BLACKBOX
    # we don't execute a mutant again if it's already in the corpus
    assert 100 <= len(generated) < 200
    for source in InputSource:
        assert counts[source].inputs == generated.count(source) > 0
        # each input has exactly one event
        events = {b: n for b, n in counts[source].hits.items() if isinstance(b, str)}
        assert sum(events.values()) == counts[source].inputs


def test_does_not_count_inputs_from_elsewhere():
    @given(st.integers())
    def f(n):
        event(str(n))

    target = fuzz_target(f)
    provider = target.provider
    # chosen by Hypothesis, as when it replays a failure, and then its re-execution
    target._execute_once(target.new_conjecture_data(choices=[10]))
    assert provider._choices_queue[0][0] is QueuePriority.STABILITY
    target.run_one()
    # from the database, or another worker
    provider._enqueue(QueuePriority.COVERING_REPLAY, (20,))
    provider._enqueue(QueuePriority.COVERING, (30,))
    while provider.count_queued:
        target.run_one()
    assert {
        "event:10",
        "event:20",
        "event:30",
    } <= provider.corpus.behavior_counts.keys()
    assert provider.source_counts == {source: SourceCounts() for source in InputSource}


def test_does_not_count_climbing(monkeypatch):
    @given(st.integers(0, 2**32))
    def f(n):
        target(n)

    fuzzer = fuzz_target(f)
    provider = fuzzer.provider
    climbing = []
    before_test_case = provider.before_test_case

    def record_state():
        before_test_case()
        if provider._state.priority is None:
            climbing.append(provider._is_climbing)

    monkeypatch.setattr(provider, "before_test_case", record_state)
    for _ in range(300):
        fuzzer.run_one()

    assert any(climbing)
    counted = sum(counts.inputs for counts in provider.source_counts.values())
    assert counted == climbing.count(False) > 0


def test_does_not_count_shrinking():
    executions = 0

    @given(st.integers())
    def f(n):
        nonlocal executions
        executions += 1
        assert n < 1000

    target = fuzz_target(f)
    while not target.has_found_failure:
        target.run_one()
    # what we ran ourselves, other than from the queue
    generated = sum(target.provider.status_counts_mutated.values())
    assert executions > generated
    # but does count the input which failed
    total = sum(c.inputs for c in target.provider.source_counts.values())
    assert total == generated


def test_counts_inputs_which_are_never_stable():
    seen = 0

    @given(st.integers())
    def f(n):
        nonlocal seen
        seen += 1
        event(str(seen))

    target = fuzz_target(f)
    for _ in range(20):
        target.run_one()
    assert not target.provider.corpus.fingerprints
    assert target.provider.source_counts[BLACKBOX].inputs == 10


def test_does_not_count_invalid_inputs():
    @given(st.booleans())
    def f(b):
        event(str(b))
        assume(b)

    target = fuzz_target(f)
    for _ in range(50):
        target.run_one()
    counts = target.provider.source_counts
    for c in counts.values():
        assert c.hits["event:True"] == c.inputs
        assert "event:False" not in c.hits
    assert 0 < sum(c.inputs for c in counts.values()) < 50


def test_blackbox_counts_estimate_probabilities(monkeypatch):
    @given(st.integers(0, 7))
    def f(n):
        event(str(n))

    target = fuzz_target(f)
    target.random.seed(0)
    target.provider.random.seed(0)
    while (counts := target.provider.source_counts[BLACKBOX]).inputs < 2000:
        target.run_one()
    # each of these also discovered something, and was then executed again
    for n in range(1, 7):
        assert 0.08 < counts.hits[f"event:{n}"] / counts.inputs < 0.17


def test_roundtrip_and_merge(db):
    inside, outside = branch("/repo/src/a.py", 1), branch("/lib/b.py", 2)
    # Python 3.11 has branches between files, but not columns
    between = branch("/repo/src/a.py", 3, end_filename="/lib/b.py", column=None)
    counts = {
        BLACKBOX: SourceCounts(10, Counter({inside: 7, "event:é": 1, between: 2})),
        MUTATION: SourceCounts(5, Counter({inside: 5, outside: 3})),
    }
    db.behavior_counts.save(
        KEY, worker_counts(counts, repository=Path("/repo")), replaces=None
    )
    # another worker, with its own checkout, and which only ever used one source
    moved = branch("/elsewhere/src/a.py", 1)
    other = {BLACKBOX: SourceCounts(4, Counter({moved: 1}))}
    db.behavior_counts.save(
        KEY,
        worker_counts(other, repository=Path("/elsewhere"), worker_uuid="b"),
        replaces=None,
    )
    for kwargs in [{"code_version": "v2"}, {"environment": "elsewhere"}]:
        db.behavior_counts.save(
            KEY, worker_counts(counts, worker_uuid="c", **kwargs), replaces=None
        )

    relative = branch("src/a.py", 1)
    between = branch("src/a.py", 3, end_filename="/lib/b.py", column=None)
    assert fetch_merged(db) == {
        BLACKBOX: SourceCounts(14, Counter({relative: 8, "event:é": 1, between: 2})),
        MUTATION: SourceCounts(5, Counter({relative: 5, outside: 3})),
    }


def test_merge_with_nothing_saved(db):
    assert fetch_merged(db) == {source: SourceCounts() for source in InputSource}


def test_counts_each_worker_once(db):
    def save(inputs, **kwargs):
        counts = {BLACKBOX: SourceCounts(inputs, Counter({"event:a": inputs}))}
        db.behavior_counts.save(KEY, worker_counts(counts, **kwargs), replaces=None)

    # as if the worker was killed before it deleted the first of these
    save(10)
    save(20)
    assert fetch_merged(db)[BLACKBOX] == SourceCounts(20, Counter({"event:a": 20}))
    # but it might have another test with the same database key
    save(3, nodeid="test_b")
    assert fetch_merged(db)[BLACKBOX].inputs == 23


def test_ignores_what_only_newer_versions_know_about(db):
    counts = worker_counts({BLACKBOX: SourceCounts(2, Counter(["event:a"]))})
    encoded = dataclasses.asdict(counts)
    encoded["inputs"] = {"from_the_future": 9, "blackbox": 2}
    encoded["events"] = {"event:a": [8, 1]}
    encoded["from_the_future"] = 1
    db.save(KEY + behavior_counts_key, json.dumps(encoded).encode())
    db.save(KEY + behavior_counts_key, b"{}")
    merged = fetch_merged(db)
    assert merged[BLACKBOX] == SourceCounts(2, Counter({"event:a": 1}))
    assert merged[MUTATION] == SourceCounts()


@given(st.integers())
def simple(n):
    if n > 100:
        pass


def test_saves_rarely():
    target = fuzz_target(simple)
    db = target.database

    def saved():
        return [c.total_inputs for c in db.behavior_counts.fetch(target.database_key)]

    def count(n):
        target.provider.source_counts[BLACKBOX].inputs = n
        target.save_progress()

    count(0)
    assert saved() == []
    count(10)
    assert saved() == [10]
    count(19)
    assert saved() == [10]
    count(20)
    assert saved() == [20]
    count(21)
    target.save_counts(stopping=True)
    assert saved() == [21]
    db.behavior_counts.save = Mock()
    target.save_counts(stopping=True)
    db.behavior_counts.save.assert_not_called()


def test_deletes_outdated_counts(monkeypatch):
    target = fuzz_target(simple)
    db, key = target.database, target.database_key
    target.code_version = "v1"
    old = time.time() - PROGRESS_EXPIRY - 1
    for kwargs in [
        {"worker_uuid": "same version", "timestamp": old},
        {"worker_uuid": "might be running", "code_version": "v0"},
        {"worker_uuid": "outdated", "code_version": "v0", "timestamp": old},
    ]:
        db.behavior_counts.save(key, worker_counts(**kwargs), replaces=None)

    def workers():
        return {c.worker_uuid for c in db.behavior_counts.fetch(key)}

    target.save_counts()
    assert "outdated" in workers()
    target.run_one()
    target.save_counts()
    assert workers() == {
        "same version",
        "might be running",
        target._saved_counts.worker_uuid,
    }

    # so that others don't do the same to us while we're running
    later = time.time() + PROGRESS_EXPIRY
    monkeypatch.setattr(hypofuzz, "wall_time", lambda: later)
    target.save_counts()
    assert target._saved_counts.timestamp == later


def test_git_root(tmp_path, monkeypatch):
    here = Path(__file__).parent
    monkeypatch.setattr(
        hypofuzz.subprocess, "check_output", Mock(return_value=f"{here}\n")
    )
    assert _git_root.__wrapped__(in_directory=tmp_path) == here
    monkeypatch.setattr(hypofuzz.subprocess, "check_output", Mock(side_effect=OSError))
    assert _git_root.__wrapped__(in_directory=tmp_path) is None


def test_counts_survive_restarts(tmp_path):
    code = """
    @given(st.integers())
    def test_a(n):
        if n > 100:
            pass

    @given(st.integers())
    def test_b(n):
        pass
    """
    test_dir, db_dir = setup_test_code(tmp_path, code)
    db = HypofuzzDatabase(DirectoryBasedExampleDatabase(db_dir))

    def fetch():
        return {
            key: found
            for key in db.fetch(test_keys_key)
            if (found := db.behavior_counts.fetch(key))
        }

    def executed(key):
        # every worker's final report, which includes replays
        final = {}
        for report in db.reports.fetch(key):
            final[report.worker_uuid] = max(
                final.get(report.worker_uuid, 0), sum(report.status_counts.values())
            )
        return final

    for n_runs in [1, 2]:
        with fuzz(test_dir):
            wait_for(
                lambda n=n_runs: len(found := fetch()) == 2
                and all(len(counts) == n for counts in found.values()),
                interval=0.1,
            )

    # test there's one record from each worker, now that both have stopped
    found = fetch()
    assert len(found) == 2
    for key, counts in found.items():
        assert len({c.worker_uuid for c in counts}) == len(counts) == 2
        assert executed(key).keys() == {c.worker_uuid for c in counts}
        # we're outside a git repository, so each run has a version of its own
        assert len({c.code_version for c in counts}) == 2
        for c in counts:
            merged = db.behavior_counts.fetch_merged(
                key, code_version=c.code_version, environment=environment()
            )
            assert sum(m.inputs for m in merged.values()) == c.total_inputs > 0
