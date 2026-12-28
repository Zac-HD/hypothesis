# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Tests where every branch is found almost at once, so that versions should tie."""

from hypothesis import given, strategies as st

small = st.integers(0, 50)


@given(st.integers(), st.integers(), st.integers())
def test_clamp(x, a, b):
    low, high = min(a, b), max(a, b)
    if x < low:
        clamped = low
    elif x > high:
        clamped = high
    else:
        clamped = x
    assert low <= clamped <= high


def add_interval(intervals, start, stop):
    """Add to a sorted list of disjoint intervals, merging any which touch."""
    before, after = [], []
    for a, b in intervals:
        if b < start:
            before.append((a, b))
        elif a > stop:
            after.append((a, b))
        else:
            start = min(a, start)
            stop = max(b, stop)
    return [*before, (start, stop), *after]


@given(st.lists(st.tuples(small, small)))
def test_intervals(pairs):
    intervals = []
    model = set()
    for start, stop in pairs:
        if start < stop:
            intervals = add_interval(intervals, start, stop)
            model |= set(range(start, stop))
    assert [i for a, b in intervals for i in range(a, b)] == sorted(model)
