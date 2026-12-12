# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

from random import Random

import pytest

from hypothesis import given, strategies as st
from hypothesis.control import BuildContext
from hypothesis.internal.conjecture.data import ConjectureData
from hypothesis.internal.conjecture.mutators import (
    duplicate_span,
    edit_sequence,
    perturb_choice,
    replace_span,
)
from hypothesis.internal.intervalsets import IntervalSet


def run(strategy, choices):
    """Draw from the strategy with these choices, and any others at random."""
    data = ConjectureData(prefix=choices, random=Random(0))
    with BuildContext(data, wrapped_test=lambda: None):
        value = data.draw(strategy)
    data.freeze()
    return value, data


def draw_at_random(strategy, random):
    data = ConjectureData(random=random)
    with BuildContext(data, wrapped_test=lambda: None):
        data.draw(strategy)
    data.freeze()
    return data


def mutants(edit, strategy, choices, *args):
    """Every value that this edit makes of the one from ``choices``."""
    _, data = run(strategy, choices)
    assert data.choices == choices
    results = []
    for seed in range(300):
        mutant = edit(data.choices, data.spans, *args, Random(seed))
        if mutant is not None:
            results.append(run(strategy, mutant)[0])
    return results


LISTS = st.lists(st.integers(0, 9))


ONE_TWO_THREE = (True, 1, True, 2, True, 3, False)


def test_edit_sequence_deletes_repeats_and_moves_list_elements():
    results = mutants(edit_sequence, LISTS, ONE_TWO_THREE)
    # deleted
    assert [1, 3] in results
    assert [] in results
    # repeated
    assert [1, 2, 2, 3] in results
    assert [1, 2, 3, 1, 2, 3] in results
    # moved
    assert [2, 1, 3] in results
    assert [3, 1, 2] in results
    # it only rearranges the elements, and never misreads what follows
    assert all(set(result) <= {1, 2, 3} for result in results)


def test_edit_sequence_handles_a_single_item():
    results = mutants(edit_sequence, LISTS, (True, 5, False))
    assert {tuple(result) for result in results} == {(), (5, 5)}


@pytest.mark.parametrize(
    "strategy, choices", [(st.integers(), (1,)), (LISTS, (False,))]
)
def test_edit_sequence_needs_a_sequence(strategy, choices):
    assert mutants(edit_sequence, strategy, choices) == []


def test_edit_sequence_edits_nested_sequences():
    choices = (True, True, 1, True, 2, False, True, True, 3, False, False)
    results = mutants(edit_sequence, st.lists(LISTS), choices)
    assert [[3], [1, 2]] in results
    assert [[2], [3]] in results
    assert [[1, 2], [3, 3]] in results


def test_replace_span_takes_a_span_with_the_same_label_from_the_donor():
    strategy = st.tuples(LISTS, st.text("ab", max_size=3))
    _, donor = run(strategy, (True, 7, True, 8, False, "ab"))
    results = mutants(
        replace_span, strategy, (True, 1, False, "b"), donor.choices, donor.spans
    )
    assert ([7, 8], "b") in results
    assert ([1], "ab") in results
    assert ([7], "b") in results or ([8], "b") in results


def test_replace_span_needs_a_matching_span():
    _, donor = run(st.text("ab"), ("a",))
    assert mutants(replace_span, LISTS, (True, 1, False), donor.choices, donor.spans) == []


def test_duplicate_span_copies_one_span_over_another():
    choices = (True, 1, True, 2, False, True, 3, False)
    results = mutants(duplicate_span, st.tuples(LISTS, LISTS), choices)
    assert ([1, 2], [1, 2]) in results
    assert ([3], [3]) in results


def test_duplicate_span_needs_two_spans_with_one_label():
    assert mutants(duplicate_span, st.integers(), (1,)) == []


@pytest.mark.parametrize(
    "strategy, value, expected",
    [
        (st.booleans(), True, {False}),
        (st.integers(0, 100), 50, {49, 51, 48, 52, 34, 66}),
        (st.floats(0, 100), 50.0, {49.0, 51.0, 18.0}),
        (st.text("abc"), "abc", {"ab", "bc", "ac", "", "abcabc", "abbc"}),
        (st.binary(), b"abc", {b"ab", b"", b"abcc"}),
    ],
)
def test_perturb_choice(strategy, value, expected):
    _, data = run(strategy, (value,))
    results = set()
    for seed in range(300):
        choices = perturb_choice(data.nodes, Random(seed))
        if choices is not None:
            results.add(run(strategy, choices)[0])
    assert expected <= results
    assert value not in results


@pytest.mark.parametrize(
    "draw",
    [
        lambda data: data.draw_integer(5, 5),
        lambda data: data.draw_integer(forced=5),
        lambda data: data.draw_string(IntervalSet.from_string("a"), max_size=0),
        lambda data: data.draw_float(min_value=1e300, forced=None),
    ],
)
def test_perturb_choice_does_nothing_it_is_not_permitted_to(draw):
    data = ConjectureData(random=Random(0), prefix=())
    draw(data)
    for seed in range(50):
        choices = perturb_choice(data.nodes, Random(seed))
        assert choices is None or choices == data.choices


@given(st.integers(0, 2**32))
def test_edits_give_choices_which_can_be_replayed(seed):
    strategy = st.lists(st.lists(st.integers() | st.text()) | st.booleans())
    random = Random(seed)
    first = draw_at_random(strategy, random)
    second_data = draw_at_random(strategy, random)
    for choices in [
        duplicate_span(first.choices, first.spans, random),
        replace_span(
            first.choices, first.spans, second_data.choices, second_data.spans, random
        ),
        edit_sequence(second_data.choices, second_data.spans, random),
        perturb_choice(second_data.nodes, random),
    ]:
        if choices is not None:
            run(strategy, choices)
