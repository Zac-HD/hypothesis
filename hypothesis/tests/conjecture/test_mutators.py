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
from hypothesis.internal.conjecture.choice import ValueHole
from hypothesis.internal.conjecture.data import ConjectureData
from hypothesis.internal.conjecture.mutators import (
    duplicate_span,
    edit_sequence,
    perturb_choice,
    randomize_span,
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
        # leaving aside those with something to draw afresh, which could be anything
        if mutant is not None and not any(isinstance(c, ValueHole) for c in mutant):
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


def holes(strategy, choices, edit):
    """The mutants of ``choices`` which have holes, with the label of each hole
    replaced by the span of choices which it stands for."""
    _, data = run(strategy, choices)
    results = set()
    for seed in range(300):
        mutant = edit(data.choices, data.spans, Random(seed))
        if mutant is not None and any(isinstance(c, ValueHole) for c in mutant):
            results.add(tuple("?" if isinstance(c, ValueHole) else c for c in mutant))
    return results


def test_edit_sequence_inserts_items_to_draw_afresh():
    results = holes(LISTS, ONE_TWO_THREE, edit_sequence)
    # an item keeps its choice to continue the list, and loses its element
    assert results == {
        (True, "?", True, 1, True, 2, True, 3, False),
        (True, 1, True, "?", True, 2, True, 3, False),
        (True, 1, True, 2, True, "?", True, 3, False),
        (True, 1, True, 2, True, 3, True, "?", False),
    }


def test_inserted_items_are_drawn_afresh():
    _, data = run(LISTS, ONE_TWO_THREE)
    lengths = set()
    for seed in range(300):
        mutant = edit_sequence(data.choices, data.spans, Random(seed))
        if any(isinstance(c, ValueHole) for c in mutant):
            ls, replayed = run(LISTS, mutant)
            assert replayed.misaligned_at is None
            assert len(ls) == 4
            lengths.add(len(ls))
    assert lengths == {4}


def test_inserted_items_have_a_hole_for_each_span_within_them():
    strategy = st.lists(st.tuples(st.integers(0, 9), st.just(None), st.booleans()))
    results = holes(strategy, (True, 1, True, False), edit_sequence)
    # the tuple is one span, so one hole
    assert results == {
        (True, "?", True, 1, True, False),
        (True, 1, True, True, "?", False),
    }


def test_inserted_items_have_no_hole_for_a_span_without_choices():
    strategy = st.lists(st.just(0), max_size=5)
    assert holes(strategy, (True, False), edit_sequence) == set()
    assert [0, 0] in mutants(edit_sequence, strategy, (True, False))


def test_randomize_span_leaves_a_hole_with_the_label_of_the_span():
    strategy = st.tuples(LISTS, st.text("ab"))
    choices = (True, 1, True, 2, False, "ab")
    _, data = run(strategy, choices)
    assert holes(strategy, choices, randomize_span) == {
        ("?", "ab"),  # the list
        (True, "?", True, 2, False, "ab"),  # an element
        (True, 1, True, "?", False, "ab"),
        (True, 1, True, 2, False, "?"),  # the text
    }
    labels = {span.label for span in data.spans}
    for seed in range(20):
        mutant = randomize_span(data.choices, data.spans, Random(seed))
        assert {c.label for c in mutant if isinstance(c, ValueHole)} <= labels


@pytest.mark.parametrize(
    "strategy, choices", [(st.just(1), ()), (st.integers(), (1,)), (LISTS, (False,))]
)
def test_randomize_span_needs_a_span_with_only_some_of_the_choices(strategy, choices):
    _, data = run(strategy, choices)
    assert randomize_span(data.choices, data.spans, Random(0)) is None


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
    assert (
        mutants(replace_span, LISTS, (True, 1, False), donor.choices, donor.spans) == []
    )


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
