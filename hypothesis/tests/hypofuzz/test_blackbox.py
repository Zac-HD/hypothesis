# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import math
import subprocess
import sys
from collections import Counter
from random import Random

import pytest

from hypothesis import event, given, strategies as st
from hypothesis.database import InMemoryExampleDatabase
from hypothesis.extra.hypofuzz import blackbox, hypofuzz
from hypothesis.extra.hypofuzz.blackbox import (
    BlackboxTracker,
    blackbox_curve,
    merge,
    merge_comparable,
)
from hypothesis.extra.hypofuzz.database import (
    BlackboxCoverage,
    HypofuzzDatabase,
    IncidenceCounts,
)
from hypothesis.extra.hypofuzz.hypofuzz import PROGRESS_EXPIRY, FuzzTarget
from hypothesis.extra.hypofuzz.utils import wall_time
from hypothesis.internal.branches import Branch, Location

from tests.hypofuzz.common import fuzz_target


def coverage(*workers, ninputs=1, counts=None, **kwargs):
    incidence = IncidenceCounts(halvings=0, counts=counts or {})
    return BlackboxCoverage(
        **{
            "worker_uuids": list(workers),
            "timestamp": 0.0,
            "code_version": "v1",
            "environment": "",
            "ninputs": ninputs,
            "elapsed_time": float(ninputs),
            "behaviors": incidence,
            "fingerprints": incidence,
            **kwargs,
        }
    )


def tracked(inputs, uuid="a"):
    tracker = BlackboxTracker()
    for behaviors in inputs:
        tracker.ninputs += 1
        tracker.update(frozenset(behaviors))
    return tracker.coverage(
        worker_uuid=uuid, timestamp=0.0, code_version="", environment=""
    )


fingerprints = st.lists(st.frozensets(st.sampled_from("abcdef")))


@given(fingerprints, fingerprints)
def test_merging_workers_is_the_same_as_one_worker(first, second):
    merged = merge([tracked(first, "a"), tracked(second, "b")])
    expected = tracked(first + second)
    assert merged.worker_uuids == ["a", "b"]
    assert merged.ninputs == expected.ninputs
    assert merged.behaviors == expected.behaviors
    assert merged.fingerprints == expected.fingerprints
    counts = Counter(b for behaviors in first + second for b in behaviors)
    assert sorted(merged.behaviors.counts.values()) == sorted(counts.values())


def test_merge_counts_each_worker_once():
    a, b, c = (
        coverage(uuid, ninputs=n, counts={"0": n})
        for uuid, n in zip("abc", [1, 2, 4], strict=True)
    )
    ab = merge([a, b])
    assert ab.behaviors.counts == {"0": 3}
    # two workers might have merged these at the same time
    assert merge([b, a]) == ab
    assert merge([a, ab, b]) == ab
    everything = merge([ab, merge([b, c]), a])
    assert everything.worker_uuids == ["a", "b", "c"]
    assert everything.ninputs == 1 + 2 + 4


def test_only_merges_what_is_comparable():
    merged = merge_comparable(
        [
            coverage("a"),
            coverage("b"),
            coverage("c", code_version="v2"),
            coverage("d", environment="other"),
        ]
    )
    assert [c.worker_uuids for c in merged] == [["a", "b"], ["c"], ["d"]]


def test_samples_the_same_items_in_each_worker(monkeypatch):
    names = [str(i) for i in range(1000)]
    monkeypatch.setattr(blackbox, "MAX_ITEMS", 100)
    small = tracked([names[:50]], "a")
    large = tracked([names], "b")
    assert small.behaviors.halvings == 0
    assert large.behaviors.halvings > 0
    assert len(large.behaviors.counts) <= 100
    merged = merge([small, large])
    # everything still in the sample has exactly the right count
    in_both = small.behaviors.counts.keys() & large.behaviors.counts.keys()
    assert 0 < len(in_both) < 50
    assert merged.behaviors.counts == {
        item: 2 if item in in_both else 1 for item in large.behaviors.counts
    }
    # and we account for what isn't
    curve = blackbox_curve([merged])
    assert 700 < curve.behaviors.seen < 1300
    assert curve.points[-1][1] == curve.behaviors.seen


HASH = """
import os, sys
os.chdir(sys.argv[1])
from hypothesis.extra.hypofuzz.blackbox import BlackboxTracker
from hypothesis.internal.branches import Branch, Location
tracker = BlackboxTracker()
path = os.path.join(os.getcwd(), "a.py")
branch = Branch.make(Location(path, 1, None), Location(path, 2, 3))
print(tracker._hash_fingerprint(frozenset([branch, "event:a", "event:\\ud800"])))
"""


def test_hashes_are_the_same_for_each_worker(tmp_path):
    hashes = set()
    for name in ["first", "second"]:
        (tmp_path / name).mkdir()
        command = [sys.executable, "-c", HASH, str(tmp_path / name)]
        hashes.add(subprocess.check_output(command))
    assert len(hashes) == 1


def test_hashes_distinguish_branches():
    locations = [Location("a.py", line, 0) for line in range(3)]
    branches = [Branch.make(a, b) for a in locations for b in locations]
    tracker = BlackboxTracker()
    assert len({tracker._hash_behavior(b) for b in branches}) == len(branches)


def test_curve_is_the_average_over_the_order_of_inputs():
    inputs = [{"a", "b"}, {"a"}, {"a", "c"}, {"a", "b", "d"}, set(), {"a", "e"}]
    curve = blackbox_curve([tracked(inputs)])
    assert curve.ninputs == curve.points[-1][0] == len(inputs)
    assert (curve.behaviors.seen, curve.behaviors.once, curve.behaviors.twice) == (
        5,
        3,
        1,
    )
    # a is in five of the inputs, b in two, and the others in one each
    assert curve.behaviors.frequencies == [(1, 3), (2, 1), (5, 1)]
    random = Random(0)
    for n, behaviors, fingerprints in curve.points:
        samples = [random.sample(inputs, n) for _ in range(5000)]
        assert behaviors == pytest.approx(
            sum(len(set().union(*sample)) for sample in samples) / 5000, abs=0.1
        )
        assert fingerprints == pytest.approx(n)


def test_curve_uses_the_version_with_the_most_inputs():
    assert blackbox_curve([]) is None
    old = [coverage(uuid, ninputs=60) for uuid in "ab"]
    new = coverage("c", ninputs=100, code_version="v2")
    assert blackbox_curve([*old, new]).ninputs == 120
    points = blackbox_curve([coverage("a", ninputs=10**9, counts={"0": 1})]).points
    assert points[-1][0] == pytest.approx(10**9)
    assert all(0 <= seen <= 1 and math.isfinite(seen) for _, seen, _ in points)


def test_saves_blackbox_coverage_as_it_grows(monkeypatch):
    @given(st.integers())
    def f(n):
        event("a")

    monkeypatch.setattr(hypofuzz, "MIN_BLACKBOX_INPUTS", 5)
    target = fuzz_target(f)
    key, entry = target.database_key, target.database.blackbox
    saves = 0
    previous = None
    for _ in range(200):
        target.run_one()
        saved = entry.fetch(key)
        ninputs = target.provider.blackbox.ninputs
        assert len(saved) == (ninputs >= 5)
        if saved != previous:
            saves += bool(saved)
            previous = saved
    assert 5 < saves < 40
    assert saved[0].ninputs > target.provider.blackbox.ninputs / 1.2


def test_merges_the_coverage_of_workers_which_have_stopped():
    @given(st.integers())
    def f(n):
        pass

    db = HypofuzzDatabase(InMemoryExampleDatabase())
    target = FuzzTarget.from_hypothesis_test(f, database=db)
    target.code_version = "v1"
    expired = wall_time() - PROGRESS_EXPIRY - 60
    old = [coverage(uuid, timestamp=expired) for uuid in "ab"]
    recent = [
        coverage("c", timestamp=wall_time()),
        coverage("d", timestamp=wall_time(), code_version="v0"),
    ]
    outdated = coverage("e", timestamp=expired, code_version="v0")
    for value in [*old, *recent, outdated]:
        db.blackbox.save(target.database_key, value)

    # it makes no difference if another worker then does the same
    for _ in range(2):
        target.merge_old_blackbox()
        saved = sorted(
            db.blackbox.fetch(target.database_key), key=lambda c: c.worker_uuids
        )
        assert saved == [merge(old), *recent]
