# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Edits to a test case which follow its structure.

Each function here takes the choices of a test case and its spans, and returns
the choices of a similar test case, or None if it has nothing to edit. Because
we only cut and paste at span boundaries, the choices after an edit usually keep
their meaning. Labels are only a best guess as to whether two spans are
equivalent, and an edit can violate a constraint, so the result is not certain
to replay as written. It is a perfectly acceptable choice sequence to try.
"""

from collections import defaultdict
from collections.abc import Sequence
from random import Random
from typing import AnyStr

from hypothesis.internal.conjecture.choice import ChoiceNode, ChoiceT, choice_permitted
from hypothesis.internal.conjecture.data import Spans

ChoicesT = tuple[ChoiceT, ...]


def duplicate_span(choices: ChoicesT, spans: Spans, random: Random) -> ChoicesT | None:
    """Copy one span over another with the same label.

    A thing that is often useful but rarely happens by accident is to generate
    the same value at multiple different points in the test case.
    """
    groups = spans.mutator_groups
    if not groups:
        return None

    group = random.choice(groups)
    (start1, end1), (start2, end2) = random.sample(group, 2)
    if start1 > start2:
        (start1, end1), (start2, end2) = (start2, end2), (start1, end1)

    if (
        start1 <= start2 <= end2 <= end1
    ):  # pragma: no cover  # flaky on conjecture-cover tests
        # One span entirely contains the other. The strategy is very
        # likely some kind of tree. e.g. we might have
        #
        #                   ┌─────┐
        #             ┌─────┤  a  ├──────┐
        #             │     └─────┘      │
        #          ┌──┴──┐            ┌──┴──┐
        #       ┌──┤  b  ├──┐      ┌──┤  c  ├──┐
        #       │  └──┬──┘  │      │  └──┬──┘  │
        #     ┌─┴─┐ ┌─┴─┐ ┌─┴─┐  ┌─┴─┐ ┌─┴─┐ ┌─┴─┐
        #     │ d │ │ e │ │ f │  │ g │ │ h │ │ i │
        #     └───┘ └───┘ └───┘  └───┘ └───┘ └───┘
        #
        # where each node is drawn from the same strategy and so
        # has the same span label. We might have selected the spans
        # corresponding to the a and c nodes, which is the entire
        # tree and the subtree of (and including) c respectively.
        #
        # There are two possible mutations we could apply in this case:
        # 1. replace a with c (replace child with parent)
        # 2. replace c with a (replace parent with child)
        #
        # (1) results in multiple partial copies of the
        # parent:
        #                 ┌─────┐
        #           ┌─────┤  a  ├────────────┐
        #           │     └─────┘            │
        #        ┌──┴──┐                   ┌─┴───┐
        #     ┌──┤  b  ├──┐          ┌─────┤  a  ├──────┐
        #     │  └──┬──┘  │          │     └─────┘      │
        #   ┌─┴─┐ ┌─┴─┐ ┌─┴─┐     ┌──┴──┐            ┌──┴──┐
        #   │ d │ │ e │ │ f │  ┌──┤  b  ├──┐      ┌──┤  c  ├──┐
        #   └───┘ └───┘ └───┘  │  └──┬──┘  │      │  └──┬──┘  │
        #                    ┌─┴─┐ ┌─┴─┐ ┌─┴─┐  ┌─┴─┐ ┌─┴─┐ ┌─┴─┐
        #                    │ d │ │ e │ │ f │  │ g │ │ h │ │ i │
        #                    └───┘ └───┘ └───┘  └───┘ └───┘ └───┘
        #
        # While (2) results in truncating part of the parent:
        #
        #                    ┌─────┐
        #                 ┌──┤  c  ├──┐
        #                 │  └──┬──┘  │
        #               ┌─┴─┐ ┌─┴─┐ ┌─┴─┐
        #               │ g │ │ h │ │ i │
        #               └───┘ └───┘ └───┘
        #
        # (1) is the same as Example IV.4. in Nautilus (NDSS '19)
        # (https://wcventure.github.io/FuzzingPaper/Paper/NDSS19_Nautilus.pdf),
        # except we do not repeat the replacement additional times
        # (the paper repeats it once for a total of two copies).
        #
        # We currently only apply mutation (1), and ignore mutation
        # (2). The reason is that the attempt generated from (2) is
        # always something that Hypothesis could easily have generated
        # itself, by simply not making various choices. Whereas
        # duplicating the exact value + structure of particular choices
        # in (1) would have been hard for Hypothesis to generate by
        # chance.
        #
        # TODO: an extension of this mutation might repeat (1) on
        # a geometric distribution between 0 and ~10 times. We would
        # need to find the corresponding span to recurse on in the new
        # choices, probably just by using the choices index.

        # case (1): duplicate the choices in start1:start2.
        return choices[:start2] + choices[start1:]
    else:
        start, end = random.choice([(start1, end1), (start2, end2)])
        replacement = choices[start:end]
        # We attempt to replace both the spans with
        # whichever choice we made. Note that this might end
        # up messing up and getting the span boundaries
        # wrong - labels matching are only a best guess as to
        # whether the two are equivalent - but it doesn't
        # really matter. It may not achieve the desired result,
        # but it's still a perfectly acceptable choice sequence
        # to try.
        return (
            choices[:start1]
            + replacement
            + choices[end1:start2]
            + replacement
            + choices[end2:]
        )


def replace_span(
    choices: ChoicesT,
    spans: Spans,
    donor_choices: ChoicesT,
    donor_spans: Spans,
    random: Random,
) -> ChoicesT | None:
    """Replace a span with one from another test case which has the same label."""
    donors = defaultdict(list)
    for span in donor_spans:
        donors[span.label].append(span)
    # the first span is the whole test case
    targets = [span for span in list(spans)[1:] if span.label in donors]
    if not targets:
        return None
    target = random.choice(targets)
    donor = random.choice(donors[target.label])
    return (
        choices[: target.start]
        + donor_choices[donor.start : donor.end]
        + choices[target.end :]
    )


def _sequences(spans: Spans) -> list[list[tuple[int, int]]]:
    """The items of each sequence, as the (start, end) of their choices.

    We take a sequence to be a run of sibling spans with the same label, like the
    elements of a list or the steps of a state machine. Both of those end with a
    span which only says to stop, so we leave the last span of a run in place.
    """
    sequences = []
    for children in spans.children:
        run: list[tuple[int, int]] = []
        label = None
        for child in children:
            span = spans[child]
            if span.label != label:
                sequences.append(run[:-1])
                run, label = [], span.label
            run.append((span.start, span.end))
        sequences.append(run[:-1])
    return [items for items in sequences if items]


def edit_sequence(choices: ChoicesT, spans: Spans, random: Random) -> ChoicesT | None:
    """Delete, repeat, or move some adjacent items of a sequence."""
    if not (sequences := _sequences(spans)):
        return None
    items = random.choice(sequences)
    # favor short slices, which are more likely to keep whatever the rest relies on
    length = random.randint(1, random.randint(1, len(items)))
    first = random.randint(0, len(items) - length)
    start, end = items[first][0], items[first + length - 1][1]
    boundaries = [items[0][0]] + [item_end for _, item_end in items]
    destinations = [b for b in boundaries if not start <= b <= end]
    edits = ("delete", "repeat", "move") if destinations else ("delete", "repeat")
    edit = random.choice(edits)
    if edit == "delete":
        return choices[:start] + choices[end:]
    if edit == "repeat":
        return choices[:end] + choices[start:]
    to = random.choice(destinations)
    if to < start:
        return choices[:to] + choices[start:end] + choices[to:start] + choices[end:]
    return choices[:start] + choices[end:to] + choices[start:end] + choices[to:]


def _edit_slice(value: AnyStr, random: Random) -> AnyStr:
    """Remove or repeat a few adjacent characters."""
    if not value:
        return value
    start = random.randrange(len(value))
    end = random.randint(start + 1, min(len(value), start + 8))
    if random.random() < 0.5:
        return value[:start] + value[end:]
    return value[:end] + value[start:]


def _perturb(value: ChoiceT, random: Random) -> ChoiceT:
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + random.choice((-1, 1)) * 2 ** random.randint(0, 8)
    if isinstance(value, str):
        return _edit_slice(value, random)
    return _edit_slice(value, random)


def perturb_choice(nodes: Sequence[ChoiceNode], random: Random) -> ChoicesT | None:
    """Make a small change to one choice: a nearby number, or a string with a
    few characters removed or repeated."""
    candidates = [i for i, node in enumerate(nodes) if not node.was_forced]
    if not candidates:
        return None
    i = random.choice(candidates)
    value = _perturb(nodes[i].value, random)
    if value == nodes[i].value or not choice_permitted(value, nodes[i].constraints):
        return None
    return (*(n.value for n in nodes[:i]), value, *(n.value for n in nodes[i + 1 :]))
