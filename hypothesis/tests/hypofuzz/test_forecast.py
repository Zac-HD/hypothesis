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
from random import Random

import pytest

from hypothesis import given, strategies as st
from hypothesis.extra.hypofuzz.forecast import (
    N_MODELS,
    PRIOR,
    Evidence,
    History,
    Rate,
    beliefs,
    forecasts,
)

rates = st.builds(Rate, st.floats(0.01, 100), st.floats(0.01, 1e4), st.floats(0.01, 1))


@st.composite
def histories(draw):
    waits = draw(st.lists(st.floats(1e-3, 100), max_size=30))
    times = [sum(waits[: i + 1]) for i in range(len(waits))]
    return History(sum(waits) + draw(st.floats(1e-3, 1e4)), times)


def forecast(history, *others):
    return forecasts([Evidence(h) for h in (history, *others)])[0]


@given(rates, st.floats(0.01, 1e4))
def test_density_is_the_rate_of_change_of_survival(rate, seconds):
    eps = seconds * 1e-4
    change = math.exp(rate.log_survival(seconds - eps)) - math.exp(
        rate.log_survival(seconds + eps)
    )
    assert math.exp(rate.log_density(seconds)) == pytest.approx(
        change / (2 * eps), rel=1e-2, abs=1e-9
    )


def test_samples_have_the_right_mean():
    rate = Rate(2.0, 5.0, p_more=0.7)
    random = Random(0)
    samples = [rate.sample(random) for _ in range(20_000)]
    assert sum(samples) / len(samples) == pytest.approx(0.7 * 2 / 5, rel=0.05)


@given(st.lists(histories(), min_size=1, max_size=5), st.floats(0.01, 1e6))
def test_forecasts_are_probabilities(tests, seconds):
    for f in forecasts([Evidence(h) for h in tests]):
        assert sum(f.weights) == pytest.approx(1)
        assert 0 <= f.p_discovery(seconds) <= f.p_discovery(2 * seconds) <= 1 + 1e-9
        assert f.sample(Random(0)) >= 0


def test_forecast_of_a_test_we_know_nothing_about():
    f = forecast(History(1e-6))
    assert f.weights == pytest.approx([p / sum(PRIOR) for p in PRIOR])


def test_expects_less_the_longer_it_has_been_quiet():
    times = [0.1, 0.2, 0.5, 1, 3]
    chances = [forecast(History(now, times)).p_discovery(10) for now in (4, 40, 400)]
    assert chances == sorted(chances, reverse=True)
    assert chances[0] > 2 * chances[-1]


def test_expects_more_of_a_test_which_keeps_going():
    steady = forecast(History(100, [float(i) for i in range(100)]))
    exhausted = forecast(History(100, [i / 100 for i in range(100)]))
    assert steady.p_discovery(10) > 0.9
    assert exhausted.p_discovery(10) < 0.05


def test_learns_from_other_tests():
    new = History(1, [0.1, 0.3, 0.9])
    exhausted = [History(1000, [0.1, 0.2])] * 20
    steady = [History(1000, [float(i) for i in range(1000)])] * 20
    assert (
        forecast(new, *exhausted).p_discovery(60)
        < forecast(new).p_discovery(60)
        < forecast(new, *steady).p_discovery(60)
    )


@given(st.lists(st.floats(-1e4, 1e3), min_size=N_MODELS, max_size=N_MODELS))
def test_beliefs_are_normalized_however_bad_the_scores(scores):
    assert sum(beliefs(scores, PRIOR)) == pytest.approx(1)


def test_extend_history():
    history = History(10, [1, 5])
    history.extend(20, [2, 3])
    assert history == History(30, [1, 5, 12, 13])
