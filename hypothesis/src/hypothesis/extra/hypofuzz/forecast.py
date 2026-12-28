# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Forecasts of when fuzzing a test will next discover something.

A discovery is an input which finds any new behaviors, or fingerprints, however
many it finds. No single model of how discoveries slow down suits every test: most
have soon found everything that they ever will, while others keep going for hours,
or go quiet and then start again. So we use several simple models, and believe each
in proportion to how well it has predicted this test so far, starting from how well
it did for other tests.
"""

import math
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from random import Random


def logsumexp(xs: Sequence[float]) -> float:
    top = max(xs)
    return top + math.log(sum(math.exp(x - top) for x in xs))


@dataclass(frozen=True, slots=True)
class Rate:
    """A belief about the rate of discoveries per second: that it's zero, because
    there are no more to make, or otherwise a draw from Gamma(shape, scale)."""

    shape: float
    scale: float
    p_more: float = 1.0

    def log_survival(self, seconds: float) -> float:
        """The log-probability of no discoveries in the next ``seconds``."""
        some_left = -self.shape * math.log1p(seconds / self.scale)
        if self.p_more == 1:
            return some_left
        return math.log1p(self.p_more * math.expm1(some_left))

    def log_density(self, seconds: float) -> float:
        """The log-density of the next discovery being in ``seconds``."""
        now = math.log(self.p_more * self.shape / self.scale)
        return now - (self.shape + 1) * math.log1p(seconds / self.scale)

    def sample(self, random: Random) -> float:
        """A draw of the rate if it isn't zero, scaled by the chance of that. If we
        drew zeros then we couldn't choose between tests which are all probably
        exhausted."""
        return self.p_more * random.gammavariate(self.shape, 1 / self.scale)


# We wait for as long again as we have waited already, or for several times longer.
SINCE_LAST_SHAPES = [0.03, 0.1, 1.0]
# The chance that each discovery was the last that there is to make.
P_LAST = 0.1


def predict(times: Sequence[float], now: float) -> list[Rate]:
    """What each of our models believes, if we made discoveries at these times."""
    # 1ms, because a discovery isn't saved until we've run the input again.
    since_last = max(now - (times[-1] if times else 0), 1e-3)

    def recent(at: float) -> Rate:
        # a constant rate over the latter half of our time
        half = max(at, 1e-3) / 2
        return Rate(0.5 + len(times) - bisect_right(times, half), half)

    p_more = 1 - P_LAST
    if times:
        # The longer it's been quiet, compared to what we would have expected at
        # the last discovery, the more likely it is that there are no more.
        quiet = math.exp(recent(times[-1]).log_survival(now - times[-1]))
        p_more = p_more * quiet / (p_more * quiet + P_LAST)
    steady = recent(now)
    return [
        *(Rate(shape, since_last) for shape in SINCE_LAST_SHAPES),
        steady,
        # a probability of zero could never be corrected
        Rate(steady.shape, steady.scale, max(p_more, 1e-9)),
    ]


N_MODELS = len(SINCE_LAST_SHAPES) + 2
# How many out of ten tests we expect each model to be right for, from campaigns
# on the tests of attrs and bidict.
PRIOR = [3.5, 1.0, 0.25, 0.25, 5.0]


@dataclass(frozen=True, slots=True)
class Forecast:
    """A mixture of our models"""

    rates: Sequence[Rate]
    weights: Sequence[float]

    def p_discovery(self, seconds: float) -> float:
        """The probability of a discovery in the next ``seconds``"""
        return sum(
            -weight * math.expm1(rate.log_survival(seconds))
            for rate, weight in zip(self.rates, self.weights, strict=True)
        )

    def quantile(self, p: float) -> float:
        """How many seconds until the probability of a discovery is ``p``, or
        infinity if that would be more than a year."""
        low, high = 0.0, 1e-3
        while self.p_discovery(high) < p:
            low, high = high, high * 2
            if high > 365 * 24 * 60 * 60:
                return math.inf
        while high - low > 1e-3 * high:
            mid = (low + high) / 2
            low, high = (mid, high) if self.p_discovery(mid) < p else (low, mid)
        return high

    def sample(self, random: Random) -> float:
        [rate] = random.choices(self.rates, self.weights)
        return rate.sample(random)


@dataclass(frozen=False, slots=True)
class History:
    """When we made each discovery, in terms of how long we had spent fuzzing"""

    seconds: float = 0.0
    discovered_at: list[float] = field(default_factory=list)

    def extend(self, seconds: float, discovered_at: Iterable[float]) -> None:
        """Add what somebody else did, as if after everything here."""
        self.discovered_at.extend(self.seconds + t for t in discovered_at)
        self.seconds += seconds


# We judge the models by what each predicted at FIRST_CHECK seconds, and then each
# time that we've spent CHECK_RATIO times as long.
FIRST_CHECK = 0.5
CHECK_RATIO = 1.5


def scores(history: History) -> list[float]:
    """The log-likelihood of each model, from its predictions about this test.

    Each prediction is of when the next discovery would be, but we only look as far
    as the next check. If we see it then we score the density there, and otherwise
    the probability of seeing nothing for that long. How long we choose to fuzz a
    test depends on what we've discovered, but not on what we're about to, so this
    isn't biased by when we stopped.
    """
    times = history.discovered_at
    totals = [0.0] * N_MODELS
    check = FIRST_CHECK
    while check < history.seconds:
        n = bisect_right(times, check)
        until = min(check * CHECK_RATIO, history.seconds)
        discovered = n < len(times) and times[n] <= until
        for i, rate in enumerate(predict(times[:n], check)):
            totals[i] += (
                rate.log_density(times[n] - check)
                if discovered
                else rate.log_survival(until - check)
            )
        check *= CHECK_RATIO
    return totals


def beliefs(scores: Sequence[float], prior: Sequence[float]) -> list[float]:
    """The probability that each model is the right one for a test"""
    logs = [math.log(p) + s for p, s in zip(prior, scores, strict=True)]
    total = logsumexp(logs)
    return [math.exp(x - total) for x in logs]


class Evidence:
    """What the history of one test tells us, which is slow to compute compared to
    combining it with that of other tests."""

    __slots__ = ("posterior", "rates", "scores", "seconds")

    def __init__(self, history: History) -> None:
        self.seconds = history.seconds
        self.rates = predict(history.discovered_at, history.seconds)
        self.scores = scores(history)
        self.posterior = beliefs(self.scores, PRIOR)


def pool(tests: Iterable[Evidence]) -> list[float]:
    """How many tests we expect each model to be right for, given all of these."""
    return [
        sum(column) for column in zip(PRIOR, *(t.posterior for t in tests), strict=True)
    ]


def forecast(test: Evidence, pooled: Sequence[float]) -> Forecast:
    """Forecast one of the tests in ``pooled``, learning from all of the others."""
    # leaving out this test, because we already count its own scores
    prior = [n - p for n, p in zip(pooled, test.posterior, strict=True)]
    return Forecast(test.rates, beliefs(test.scores, prior))


def forecasts(tests: Sequence[Evidence]) -> list[Forecast]:
    pooled = pool(tests)
    return [forecast(test, pooled) for test in tests]
