# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What we would have covered without mutation.

Each worker counts how many of the inputs which it generated from scratch had each
behavior and fingerprint, whether or not a mutated input had them first. Such inputs
are independent and identically distributed, so we can add up the counts from any
number of workers, and from those estimate what any number of inputs would cover.
"""

import hashlib
import math
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from hypothesis.extra.hypofuzz.corpus import Behavior, Fingerprint
from hypothesis.extra.hypofuzz.database import BlackboxCoverage, IncidenceCounts
from hypothesis.internal.branches import Branch

HASH_BITS = 48
# A test might have very many fingerprints, so we only save the counts for a sample
# of about this many, which is enough for an error of a few percent.
MAX_ITEMS = 2048
CURVE_POINTS = 50


class BlackboxTracker:
    """Counts what one worker has covered with inputs it generated from scratch."""

    def __init__(self) -> None:
        self.ninputs = 0
        self.elapsed_time = 0.0
        self.behaviors: Counter[Behavior] = Counter()
        self.fingerprints: Counter[Fingerprint] = Counter()
        # Other workers might have a checkout of the same code somewhere else
        self._root = os.path.join(os.getcwd(), "")
        self._behavior_hashes: dict[Behavior, int] = {}
        self._fingerprint_hashes: dict[Fingerprint, int] = {}

    def update(self, fingerprint: Fingerprint) -> None:
        self.behaviors.update(fingerprint)
        self.fingerprints[fingerprint] += 1

    # The builtin hash() of a string is different in each process.
    def _hash_behavior(self, behavior: Behavior) -> int:
        if behavior not in self._behavior_hashes:
            parts: Any = behavior
            if isinstance(behavior, Branch):
                parts = [
                    (filename.removeprefix(self._root), line, column)
                    for filename, line, column in (behavior.start, behavior.end)
                ]
            digest = hashlib.sha1(repr(parts).encode("utf-8", "backslashreplace"))
            self._behavior_hashes[behavior] = int.from_bytes(
                digest.digest()[: HASH_BITS // 8], "big"
            )
        return self._behavior_hashes[behavior]

    def _hash_fingerprint(self, fingerprint: Fingerprint) -> int:
        if fingerprint not in self._fingerprint_hashes:
            # a sum, because the order of a set is also different in each process
            self._fingerprint_hashes[fingerprint] = sum(
                map(self._hash_behavior, fingerprint)
            ) % (1 << HASH_BITS)
        return self._fingerprint_hashes[fingerprint]

    def coverage(
        self, *, worker_uuid: str, timestamp: float, code_version: str, environment: str
    ) -> BlackboxCoverage:
        return BlackboxCoverage(
            worker_uuids=[worker_uuid],
            timestamp=timestamp,
            code_version=code_version,
            environment=environment,
            ninputs=self.ninputs,
            elapsed_time=self.elapsed_time,
            behaviors=_sample(
                {_key(self._hash_behavior(b)): n for b, n in self.behaviors.items()}
            ),
            fingerprints=_sample(
                {
                    _key(self._hash_fingerprint(f)): n
                    for f, n in self.fingerprints.items()
                }
            ),
        )


def _key(item_hash: int) -> str:
    return f"{item_hash:0{HASH_BITS // 4}x}"


def _sample(counts: Mapping[str, int], *, halvings: int = 0) -> IncidenceCounts:
    # Keeping the items with the smallest hashes means that every worker samples the
    # same items, so we still know exactly how often each was seen between them.
    while True:
        limit = _key((1 << (HASH_BITS - halvings)) - 1)
        counts = {key: n for key, n in counts.items() if key <= limit}
        if len(counts) <= MAX_ITEMS:
            return IncidenceCounts(halvings=halvings, counts=counts)
        halvings += 1


def _merge_counts(incidences: list[IncidenceCounts]) -> IncidenceCounts:
    total: Counter[str] = Counter()
    for incidence in incidences:
        total.update(incidence.counts)
    return _sample(total, halvings=max(i.halvings for i in incidences))


def merge(coverages: Iterable[BlackboxCoverage]) -> BlackboxCoverage:
    """Combine what several workers covered, each with the same code_version and
    environment."""
    # Several workers might each have saved a merger of the same others. Count each
    # worker only once, by skipping anything which overlaps with what we have.
    disjoint: list[BlackboxCoverage] = []
    seen: set[str] = set()
    for coverage in sorted(coverages, key=lambda c: (-c.ninputs, c.worker_uuids)):
        if seen.isdisjoint(coverage.worker_uuids):
            disjoint.append(coverage)
            seen.update(coverage.worker_uuids)
    assert len({(c.code_version, c.environment) for c in disjoint}) == 1
    return BlackboxCoverage(
        # sorted, so that workers which merge the same things save the same value
        worker_uuids=sorted(seen),
        timestamp=max(c.timestamp for c in disjoint),
        code_version=disjoint[0].code_version,
        environment=disjoint[0].environment,
        ninputs=sum(c.ninputs for c in disjoint),
        elapsed_time=math.fsum(c.elapsed_time for c in disjoint),
        behaviors=_merge_counts([c.behaviors for c in disjoint]),
        fingerprints=_merge_counts([c.fingerprints for c in disjoint]),
    )


def merge_comparable(coverages: Iterable[BlackboxCoverage]) -> list[BlackboxCoverage]:
    """Merge those which are of the same code, in the same environment."""
    groups = defaultdict(list)
    for coverage in coverages:
        groups[(coverage.code_version, coverage.environment)].append(coverage)
    return [merge(group) for group in groups.values()]


@dataclass(frozen=True, slots=False)
class IncidenceSummary:
    """How many things were seen at all, and in exactly one or two inputs."""

    seen: float
    once: float
    twice: float
    # (n, how many things were seen in exactly n inputs), from the rarest
    frequencies: list[tuple[int, int]]


@dataclass(frozen=True, slots=False)
class BlackboxCurve:
    """What we expect to cover with some number of inputs from scratch, and what
    we need to extrapolate that to more inputs than we have."""

    ninputs: int
    elapsed_time: float
    behaviors: IncidenceSummary
    fingerprints: IncidenceSummary
    # (ninputs, behaviors, fingerprints)
    points: list[tuple[int, float, float]]


def _expected_seen(incidence: IncidenceCounts, *, total: int, ninputs: int) -> float:
    """How many things we'd expect to see in a random ``ninputs`` of our ``total``
    inputs."""

    def log_choose(n: int) -> float:
        # without the lgamma(ninputs + 1) term, which would cancel
        return math.lgamma(n + 1) - math.lgamma(n - ninputs + 1)

    expected = 0.0
    for count, items in Counter(incidence.counts.values()).items():
        # the probability that none of them are among the inputs with this item
        missed = (
            math.exp(log_choose(total - count) - log_choose(total))
            if ninputs <= total - count
            else 0
        )
        expected += items * (1 - missed)
    return expected * 2**incidence.halvings


def _summary(incidence: IncidenceCounts) -> IncidenceSummary:
    items = Counter(incidence.counts.values())
    scale = 2**incidence.halvings
    return IncidenceSummary(
        seen=len(incidence.counts) * scale,
        once=items[1] * scale,
        twice=items[2] * scale,
        frequencies=[(n, k * scale) for n, k in sorted(items.items())],
    )


def blackbox_curve(coverages: Iterable[BlackboxCoverage]) -> BlackboxCurve | None:
    """Our best estimate of coverage without mutation, using every worker which we
    can compare. If there's more than one version of the code or environment, we use
    whichever had the most inputs."""
    merged = merge_comparable(coverages)
    if not merged:
        return None
    best = max(merged, key=lambda c: c.ninputs)
    total = best.ninputs
    # evenly spaced on a log scale
    ninputs = sorted(
        {round(total ** (i / (CURVE_POINTS - 1))) for i in range(CURVE_POINTS)}
    )
    return BlackboxCurve(
        ninputs=total,
        elapsed_time=best.elapsed_time,
        behaviors=_summary(best.behaviors),
        fingerprints=_summary(best.fingerprints),
        points=[
            (
                n,
                _expected_seen(best.behaviors, total=total, ninputs=n),
                _expected_seen(best.fingerprints, total=total, ninputs=n),
            )
            for n in ninputs
        ],
    )
