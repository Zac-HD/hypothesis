# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import abc
from random import Random

from hypothesis.extra.hypofuzz.corpus import Corpus, Fingerprint
from hypothesis.internal.conjecture.mutators import (
    MutantT,
    duplicate_span,
    edit_sequence,
    perturb_choice,
    randomize_span,
    replace_span,
)


class Mutator(abc.ABC):
    def __init__(self, corpus: Corpus, random: Random) -> None:
        self.corpus = corpus
        self.random = random

    @abc.abstractmethod
    def generate_choices(self) -> MutantT:
        """
        Generate a choice sequence, usually by choosing and mutating examples from
        the corpus.
        """
        raise NotImplementedError


class BlackBoxMutator(Mutator):
    def generate_choices(self) -> MutantT:
        """Return an empty prefix, triggering blackbox random generation.

        This 'null mutator' is sometimes useful because - doing no work - it's very
        fast, and it provides a good baseline for comparisons.
        """
        return ()


class SpanMutator(Mutator):
    def _get_weights(self) -> list[float]:
        # (1 / rarest_behavior_count) for each choice sequence
        #
        # This is related to the AFL-fast trick, but doesn't track the transition
        # probabilities - just node densities in the markov chain.
        def _weight(fingerprint: Fingerprint) -> float:
            return 1 / min(
                self.corpus.behavior_counts[behavior] for behavior in fingerprint
            )

        weights = [
            # it's possible for a fingerprint to be empty. If it is, we expect
            # that to be the *only* fingerprint in the corpus, so it doesn't
            # matter what weight we assign to it (but we can't error by giving
            # an empty iterable to `min`, or dividing by zero with `total`.)
            (_weight(fingerprint) if fingerprint else 1)
            for fingerprint in self.corpus.fingerprints
        ]
        total = sum(weights)
        return [x / total for x in weights]

    def generate_choices(self) -> MutantT:
        """Make one edit to a known choice sequence, which follows its structure:
        the spans that Hypothesis recorded as each strategy drew its part.
        """
        fingerprints = list(self.corpus.fingerprints)
        if not fingerprints:
            return ()
        random = self.random
        parent, donor = random.choices(fingerprints, weights=self._get_weights(), k=2)
        nodes, spans = self.corpus.fingerprints[parent], self.corpus.spans[parent]
        choices = tuple(n.value for n in nodes)
        donor_choices = tuple(n.value for n in self.corpus.fingerprints[donor])
        edits = [
            lambda: duplicate_span(choices, spans, random),
            lambda: replace_span(
                choices, spans, donor_choices, self.corpus.spans[donor], random
            ),
            lambda: edit_sequence(choices, spans, random),
            lambda: randomize_span(choices, spans, random),
            lambda: perturb_choice(nodes, random),
            # keep the start, and draw the rest afresh
            lambda: choices[: random.randrange(len(choices) + 1)],
        ]
        random.shuffle(edits)
        for edit in edits:
            mutant = edit()
            if mutant is not None and mutant != choices:
                return mutant
        return ()


class RadamsaMutator(Mutator):
    # TODO: based on https://github.com/tsundokul/pyradamsa
    # I *expect* this to be useful mostly for evaluation, and I'd rather not
    # have the dependency, but I guess it could surprise me.
    # (expectation/evaluation is to quantify the advantages of structure-aware
    # mutation given Hypothesis' designed-for-that IR format)
    pass
