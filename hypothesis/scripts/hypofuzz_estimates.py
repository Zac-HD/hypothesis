# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Prototype: predict when HypoFuzz will next discover something, using only the
reports which are already in the database, and backtest those predictions.

    python hypofuzz_estimates.py estimate .hypothesis/examples [--price 0.04]
    python hypofuzz_estimates.py backtest .hypothesis/examples [more/examples ...]

A *discovery* is an input which increased the number of behaviors (or of
fingerprints), however many it added. Each saves a report which is never deleted,
so the reports of a test tell us when every one of them happened, on a clock which
counts the seconds that all workers have spent on that test.
"""

import argparse
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

from hypothesis.database import DirectoryBasedExampleDatabase
from hypothesis.extra.hypofuzz.dashboard.test import Test
from hypothesis.extra.hypofuzz.database import HypofuzzDatabase, Report
from hypothesis.extra.hypofuzz.database.database import test_keys_key


@dataclass(frozen=True)
class History:
    """The discoveries in the first ``now`` seconds of fuzzing something."""

    now: float
    times: Sequence[float]
    # how many behaviors each discovery added
    sizes: Sequence[int]
    # (seconds of fuzzing, timestamp) for each report
    clock: Sequence[tuple[float, float]] = ()

    def until(self, now: float) -> "History":
        n = bisect_right(self.times, now)
        return History(now, self.times[:n], self.sizes[:n])

    def timestamp(self, now: float) -> float:
        """An upper bound on when we had spent ``now`` seconds."""
        return self.clock[bisect_left(self.clock, (now, 0.0))][1]


def history(reports: Sequence[Report], *, attr: str) -> History:
    by_worker = defaultdict(list)
    for report in sorted(reports, key=lambda r: r.elapsed_time):
        by_worker[report.worker_uuid].append(report)
    test = Test(
        database_key=reports[0].database_key,
        nodeid=reports[0].nodeid,
        rolling_observations=[],
        corpus_observations=[],
        reports_by_worker=by_worker,
        failures={},
        fatal_failure=None,
    )
    # Workers replay each other's discoveries, and their own after a restart, so
    # only a new maximum is a discovery.
    best = 0
    times, sizes = [], []
    clock = test.linear_elapsed_time()
    for report, now in zip(test.linear_reports, clock, strict=True):
        if (value := getattr(report, attr)) > best:
            times.append(now)
            sizes.append(value - best)
            best = value
    timestamps = [report.timestamp_monotonic for report in test.linear_reports]
    return History(
        now=clock[-1] if clock else 0.0,
        times=times,
        sizes=sizes,
        clock=list(zip(clock, timestamps, strict=True)),
    )


# Each estimator maps a history to a log-survival function: the log-probability
# that we'll discover nothing in the next h seconds.
LogSurvival = Callable[[float], float]
Estimator = Callable[[History], LogSurvival]


def lomax(shape: float, scale: float) -> LogSurvival:
    # A Poisson process, with a Gamma(shape, scale) posterior over its rate.
    return lambda h: -shape * math.log1p(h / scale)


def since_last(shape: float = 1.0) -> Estimator:
    """We expect to wait in proportion to how long we have already waited, which
    is the only sign of progress that the dashboard currently shows. A low
    ``shape`` says that we've probably found everything."""

    def estimator(hist: History) -> LogSurvival:
        waited = hist.now - (hist.times[-1] if hist.times else 0.0)
        return lomax(shape, max(waited, 1e-3))

    return estimator


def scheduler(hist: History, *, count_behaviors: bool = True) -> LogSurvival:
    """bayes.BehaviorRate, as we use to choose which test to fuzz."""
    sizes = hist.sizes if count_behaviors else [1] * len(hist.times)
    behaviors = sum(n * t / hist.now for t, n in zip(hist.times, sizes, strict=True))
    return lomax(1.0 + behaviors, 0.01 + hist.now / 2)


def window(fraction: float) -> Estimator:
    """A constant rate, over the last ``fraction`` of our time."""

    def estimator(hist: History) -> LogSurvival:
        start = hist.now * (1 - fraction)
        n = len(hist.times) - bisect_right(hist.times, start)
        return lomax(0.5 + n, hist.now - start)

    return estimator


def power_law(*, shape: float = 1.0, scale: float = 1.0) -> Estimator:
    """A rate which falls as a power of the time spent, so that we expect to have
    made ``c * t**b`` discoveries by time ``t``.

    Given how many discoveries there were by ``now``, each log(now / t) is an
    independent draw from Exponential(b), so a Gamma(shape, scale) prior over b is
    conjugate, and so is the expected number of discoveries by ``now``. Integrating
    both out leaves the same form as a constant rate, but in log(time).
    """

    def estimator(hist: History) -> LogSurvival:
        n = len(hist.times)
        logs = sum(math.log(hist.now / max(t, 1e-6)) for t in hist.times)
        a, b = shape + n, scale + logs
        return lambda h: -a * math.log1p((n + 1) * math.log1p(h / hist.now) / b)

    return estimator


def exhaustible(estimator: Estimator, *, p_last: float) -> Estimator:
    """Each discovery was the last that this test will ever make with probability
    ``p_last``, and otherwise ``estimator`` is right.

    The longer it is since the last discovery, compared to what ``estimator`` would
    have expected at that time, the more likely it is that there are no more.
    """

    def wrapped(hist: History) -> LogSurvival:
        log_survival = estimator(hist)
        silence = 0.0
        if hist.times and hist.now > hist.times[-1]:
            last = hist.times[-1]
            silence = estimator(hist.until(last))(hist.now - last)
        weights = [math.log(p_last), math.log1p(-p_last) + silence]
        total = logsumexp(weights)
        return lambda h: logsumexp([weights[0], weights[1] + log_survival(h)]) - total

    return wrapped


def logsumexp(xs: Sequence[float]) -> float:
    top = max(xs)
    return top + math.log(sum(math.exp(x - top) for x in xs))


EXPERTS: dict[str, Estimator] = {
    **{f"since last, shape {a}": since_last(a) for a in [0.03, 0.1, 0.3, 1.0]},
    **{f"window {f:.0%}": window(f) for f in [1.0, 0.5, 0.25, 0.1]},
    "power law": power_law(),
    **{
        f"window 50%, p_last {p}": exhaustible(window(0.5), p_last=p)
        for p in [0.03, 0.1, 0.3, 0.6]
    },
}
ESTIMATORS: dict[str, Estimator] = {
    "scheduler": scheduler,
    "scheduler, by discovery": lambda h: scheduler(h, count_behaviors=False),
    **EXPERTS,
}


def mixture(parts: Sequence[LogSurvival], log_weights: Sequence[float]) -> LogSurvival:
    total = logsumexp(log_weights)
    return lambda h: (
        logsumexp([w + p(h) for w, p in zip(log_weights, parts, strict=True)]) - total
    )


# How many tests' worth of evidence a prior from other campaigns counts for.
PRIOR_TESTS = 10


def log_weights(
    own_scores: Sequence[float],
    posteriors: Sequence[Sequence[float]],
    prior: Sequence[float],
) -> list[float]:
    """How much to believe each expert about a test, given the total score of their
    predictions for it, and our normalized belief in each about every other test.

    This is Bayes' rule, where the prior is how common it is for each expert to be
    right about other tests. So we know what to expect of a new test, but can still
    learn that this one is different. ``prior`` is the same thing from earlier
    campaigns, if we have any.
    """
    counts = [sum(column) for column in zip(prior, *posteriors, strict=True)]
    return [math.log(n) + s for n, s in zip(counts, own_scores, strict=True)]


def normalized(log_weights: Sequence[float]) -> list[float]:
    total = logsumexp(log_weights)
    return [math.exp(w - total) for w in log_weights]


def recalibrated(
    log_survival: LogSurvival, *, observed: float, expected: float
) -> LogSurvival:
    """Correct a prediction for how many discoveries there really were across all
    tests, when we predicted ``expected`` of them.

    This scales the hazard by an unknown constant with a Gamma(1, 1) prior. Many
    tests run out of behaviors in seconds. One test can't tell us how common that
    is, so on its own each expects too much.
    """
    a, b = 1 + observed, 1 + expected
    return lambda h: -a * math.log1p(-log_survival(h) / b)


def quantile(log_survival: LogSurvival, p: float) -> float:
    """The time by which we'll have made a discovery with probability ``p``."""
    target = math.log1p(-p)
    low, high = 0.0, 1.0
    while log_survival(high) > target:
        high *= 2
        if high > 1e12:
            return math.inf
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if log_survival(mid) > target else (low, mid)
    return high


# ---- Backtesting ----
#
# At each of several times in a history, we predict when the next discovery will
# be from what came before, and then look. The test might get no more time before
# that happens, and which tests get more time depends on their discoveries, so to
# only look at the predictions that we saw through would be biased. We can instead
# score what we did see, which is sound because the scheduler can't see the future:
#
# * the score is the log-density of the next discovery, or the log-survival up to
#   the end if there wasn't one, and
# * whatever we predict, the cumulative hazard up to whichever of those comes first
#   has the same expectation as the number of discoveries (zero or one), if the
#   predictions are right.

ORIGIN_RATIO = 1.5


def origins(hist: History, *, start: float = 0.5) -> list[float]:
    times = []
    while start < hist.now:
        times.append(start)
        start *= ORIGIN_RATIO
    return times


def outcome(hist: History, origin: float) -> tuple[float, bool]:
    """How long until the next discovery, or the next origin if that's sooner, so
    that each discovery counts towards only one prediction."""
    end = min(hist.now, origin * ORIGIN_RATIO)
    i = bisect_right(hist.times, origin)
    if i < len(hist.times) and hist.times[i] <= end:
        return hist.times[i] - origin, True
    return end - origin, False


def log_score(
    log_survival: LogSurvival, origin: float, wait: float, discovered: bool
) -> float:
    if not discovered:
        return log_survival(wait)
    # relative to the origin, so that scores don't depend on our units
    eps = 1e-4 * origin
    start, end = max(wait - eps, 0), wait + eps
    before, after = log_survival(start), log_survival(end)
    density = -math.expm1(after - before) / ((end - start) / origin)
    return before + math.log(max(density, 1e-300))


def score(estimator: Estimator, hist: History, origin: float) -> float:
    return log_score(estimator(hist.until(origin)), origin, *outcome(hist, origin))


@dataclass(frozen=True)
class Prediction:
    log_survival: LogSurvival
    origin: float
    wait: float
    discovered: bool
    # which history this is for
    test: int
    # when we made this prediction, and when we knew how it turned out
    made_at: float
    known_at: float

    @property
    def score(self) -> float:
        return log_score(self.log_survival, self.origin, self.wait, self.discovered)

    @property
    def expected(self) -> float:
        return -self.log_survival(self.wait)

    @property
    def probability(self) -> float:
        return -math.expm1(self.log_survival(self.origin * (ORIGIN_RATIO - 1)))


def predict(histories: Sequence[History], estimator: Estimator) -> list[Prediction]:
    predictions = []
    for test, hist in enumerate(histories):
        for origin in origins(hist):
            wait, discovered = outcome(hist, origin)
            predictions.append(
                Prediction(
                    estimator(hist.until(origin)),
                    origin,
                    wait,
                    discovered,
                    test,
                    made_at=hist.timestamp(origin),
                    known_at=hist.timestamp(min(origin + wait, hist.now)),
                )
            )
    return predictions


def recalibrate(predictions: Sequence[Prediction]) -> list[Prediction]:
    """Recalibrate each prediction using those we already knew the outcome of."""
    result = []
    for p in predictions:
        known = [q for q in predictions if q.known_at <= p.made_at]
        result.append(
            replace(
                p,
                log_survival=recalibrated(
                    p.log_survival,
                    observed=sum(q.discovered for q in known),
                    expected=sum(q.expected for q in known),
                ),
            )
        )
    return result


def load(path: Path) -> dict[str, list[Report]]:
    raw = DirectoryBasedExampleDatabase(path)
    db = HypofuzzDatabase(raw)
    reports = [db.reports.fetch(key) for key in raw.fetch(test_keys_key)]
    return {rs[0].nodeid: rs for rs in reports if rs}


def combine(
    by_expert: Sequence[Sequence[Prediction]], prior: Sequence[float]
) -> list[Prediction]:
    """Weight the experts for each prediction by how good their predictions were,
    out of those that we already knew the outcome of."""
    scores = [[p.score for p in predictions] for predictions in by_expert]
    columns = list(zip(*scores, strict=True))
    result = []
    for i, p in enumerate(by_expert[0]):
        totals = defaultdict(lambda: [0.0] * len(by_expert))
        for q, column in zip(by_expert[0], columns, strict=True):
            if q.known_at <= p.made_at:
                totals[q.test] = [
                    a + b for a, b in zip(totals[q.test], column, strict=True)
                ]
        own = totals.pop(p.test, [0.0] * len(by_expert))
        weights = log_weights(own, [normalized(t) for t in totals.values()], prior)
        parts = [predictions[i].log_survival for predictions in by_expert]
        result.append(replace(p, log_survival=mixture(parts, weights)))
    return result


BINS = [0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.01]


def load_histories(path: Path, *, attr: str) -> list[History]:
    return [history(reports, attr=attr) for reports in load(path).values()]


def whole_campaign(paths: Sequence[Path], *, attr: str) -> list[History]:
    """Each campaign as a single history, for predicting when we'll next discover
    something in any test, however the scheduler shares our time between them."""
    result = []
    for path in paths:
        events = []
        for hist in load_histories(path, attr=attr):
            discovered = dict(zip(hist.times, hist.sizes, strict=True))
            previous = 0.0
            for now, timestamp in hist.clock:
                events.append((timestamp, now - previous, discovered.get(now, 0)))
                previous = now
        now, times, sizes, clock = 0.0, [], [], []
        for timestamp, elapsed, size in sorted(events):
            now += elapsed
            clock.append((now, timestamp))
            if size:
                times.append(now)
                sizes.append(size)
        result.append(History(now, times, sizes, clock))
    return result


def totals(histories: Sequence[History]) -> list[list[float]]:
    """The score of each expert's predictions, for each test"""
    return [
        [sum(score(e, hist, t) for t in origins(hist)) for e in EXPERTS.values()]
        for hist in histories
    ]


def learn_prior(histories: Sequence[History]) -> list[float]:
    counts = [1 / len(EXPERTS)] * len(EXPERTS)
    # expectation-maximization for the share of tests that each expert is right for
    scores = totals(histories)
    for _ in range(20 if scores else 0):
        posteriors = [
            normalized([math.log(n) + s for n, s in zip(counts, own, strict=True)])
            for own in scores
        ]
        counts = [
            1 / len(EXPERTS) + sum(col) for col in zip(*posteriors, strict=True)
        ]
    scale = min(1, PRIOR_TESTS / sum(counts))
    return [n * scale for n in counts]


def print_backtest(
    paths: Sequence[Path], *, attr: str, train: Sequence[Path], whole: bool
) -> None:
    if whole:
        campaigns = [[h] for h in whole_campaign(paths, attr=attr)]
        training = whole_campaign(train, attr=attr)
    else:
        campaigns = [load_histories(path, attr=attr) for path in paths]
        training = [h for path in train for h in load_histories(path, attr=attr)]
    prior = learn_prior(training)
    n = sum(len(origins(h)) for c in campaigns for h in c)
    of = "campaigns" if whole else "tests"
    print(f"\n{attr}: {n} predictions for {sum(map(len, campaigns))} {of}")
    print("observed / expected discoveries, by the predicted probability of one")
    labels = [f"<{high:.0%}" for high in BINS[1:-1]] + ["more"]
    print(
        f"{'':28}{'score':>7}{'overall':>9}  " + "".join(f"{x:>13}" for x in labels)
    )
    for name, estimator in ESTIMATORS.items():
        by_campaign = [predict(c, estimator) for c in campaigns]
        print_calibration(name, by_campaign)
        print_calibration("  recalibrated", [recalibrate(ps) for ps in by_campaign])
    combined = [
        combine([predict(c, e) for e in EXPERTS.values()], prior) for c in campaigns
    ]
    print_calibration("combined", combined)
    print_calibration("  recalibrated", [recalibrate(ps) for ps in combined])


def print_calibration(name: str, by_campaign: Sequence[Sequence[Prediction]]) -> None:
    predictions = [p for ps in by_campaign for p in ps]
    cells = []
    for low, high in pairwise(BINS):
        group = [p for p in predictions if low <= p.probability < high]
        observed = sum(p.discovered for p in group)
        cells.append(f"{observed}/{sum(p.expected for p in group):.1f}")
    score = sum(p.score for p in predictions) / len(predictions)
    observed = sum(p.discovered for p in predictions)
    overall = observed / sum(p.expected for p in predictions)
    print(f"{name:28}{score:7.3f}{overall:9.2f}  " + "".join(f"{c:>13}" for c in cells))


def format_time(seconds: float) -> str:
    if seconds > 3650 * 86400:
        return ">10y"
    for unit, size in [("d", 86400), ("h", 3600), ("m", 60)]:
        if seconds >= size:
            return f"{seconds / size:.1f}{unit}"
    return f"{seconds:.1f}s"


def estimate(
    histories: Sequence[History], prior: Sequence[float]
) -> list[LogSurvival]:
    """Our best prediction for each test, as of its latest report."""
    scores = totals(histories)
    posteriors = [normalized(t) for t in scores]
    return [
        mixture(
            [e(hist) for e in EXPERTS.values()],
            log_weights(own, posteriors[:i] + posteriors[i + 1 :], prior),
        )
        for i, (hist, own) in enumerate(zip(histories, scores, strict=True))
    ]


# A worker which hasn't saved a report for this long, in seconds, has stopped.
ACTIVE_WITHIN = 5 * 60


def print_summary(
    path: Path, *, attr: str, price: float | None, train: Sequence[Path]
) -> float:
    """Returns how many seconds workers take for each second of fuzzing, because
    elapsed_time leaves out the time spent between inputs."""
    by_worker = defaultdict(list)
    for reports in load(path).values():
        for report in reports:
            by_worker[report.worker_uuid].append(report.timestamp)
    latest = max(max(ts) for ts in by_worker.values())
    active = sum(max(ts) > latest - ACTIVE_WITHIN for ts in by_worker.values())
    worked = sum(max(ts) - min(ts) for ts in by_worker.values())

    [hist] = whole_campaign([path], attr=attr)
    overhead = worked / hist.now
    prior = learn_prior(whole_campaign(train, attr=attr))
    [log_survival] = estimate([hist], prior)
    median = quantile(log_survival, 0.5) * overhead
    cost = "" if price is None else f", costing {median / 3600 * price:.2g}"
    print(
        f"{path}: {active} of {len(by_worker)} workers active, after "
        f"{format_time(worked)} of work including {format_time(hist.now)} in tests.\n"
        f"50% chance of new {attr} in some test within {format_time(median)} of work"
        f"{cost}, or {format_time(median / active)} for the active workers."
    )
    return overhead


def print_estimates(
    path: Path, *, attr: str, price: float | None, train: Sequence[Path]
) -> None:
    overhead = print_summary(path, attr=attr, price=price, train=train)
    histories = {
        nodeid: hist
        for nodeid, reports in load(path).items()
        if (hist := history(reports, attr=attr)).now > 0
    }
    prior = learn_prior([h for p in train for h in load_histories(p, attr=attr)])
    rows = sorted(
        zip(estimate(list(histories.values()), prior), histories.items(), strict=True),
        key=lambda row: quantile(row[0], 0.5),
    )
    print(
        f"{'fuzzed':>8}{attr:>14}{'in 1 min':>10}{'in 1 hour':>10}{'50% by':>9}"
        + ("    cost" if price is not None else "")
    )
    for log_survival, (nodeid, hist) in rows:
        minute, hour = (-math.expm1(log_survival(t)) for t in (60, 3600))
        median = quantile(log_survival, 0.5)
        cost = "" if price is None else f"{median * overhead / 3600 * price:8.2g}"
        print(
            f"{format_time(hist.now):>8}{sum(hist.sizes):>14}{minute:>10.1%}"
            f"{hour:>10.1%}{format_time(median):>9}{cost}  {nodeid}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["estimate", "backtest"])
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument(
        "--of", choices=["behaviors", "fingerprints"], default="behaviors"
    )
    parser.add_argument("--price", type=float, help="cost of a worker, per hour")
    parser.add_argument(
        "--train", nargs="*", type=Path, default=[], help="earlier campaigns"
    )
    parser.add_argument(
        "--whole",
        action="store_true",
        help="backtest the next discovery in any test, not in each",
    )
    args = parser.parse_args()
    if args.command == "backtest":
        print_backtest(
            args.paths, attr=args.of, train=args.train, whole=args.whole
        )
    else:
        for path in args.paths:
            print_estimates(path, attr=args.of, price=args.price, train=args.train)


if __name__ == "__main__":
    main()
