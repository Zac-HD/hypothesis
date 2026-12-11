RELEASE_TYPE: minor

This release stabilizes :ref:`observability <observability>`, which is no
longer experimental.

When observability is enabled, Hypothesis records data about each test case -
including a timing breakdown, coverage information, a representation of the
arguments, and the outcome - and by default writes it to the
``.hypothesis/observed`` directory in an analysis-ready
`jsonlines <https://jsonlines.org/>`_ format.

Observability can now be enabled with the new |settings.observability| setting.
For fine-grained control - including in-memory delivery to your own callbacks,
and opt-in recording of the choice sequence - pass the new |ObservabilityConfig|
class, which is not yet stable and may change in a minor release.
See :ref:`Configuring observability <observability-configuration>` for details.

The experimental ``HYPOTHESIS_EXPERIMENTAL_OBSERVABILITY``,
``HYPOTHESIS_EXPERIMENTAL_OBSERVABILITY_CHOICES``, and
``HYPOTHESIS_EXPERIMENTAL_OBSERVABILITY_NOCOVER`` environment variables are
deprecated in favor of |settings.observability| - to configure observability
from your environment, use a settings profile conditioned on an environment
variable of your choice.

:doc:`HypoFuzz </hypofuzz/index>` now collects branch coverage with much less
overhead on Python 3.14 and later, especially for tests which spend their time
in loops.

Collecting coverage for observability, and shrinking a failing test with the
:obj:`~hypothesis.Phase.explain` phase enabled, are also faster on Python 3.12
and later.

This release also fixes several bugs in :doc:`HypoFuzz </hypofuzz/index>`:

- ``setUpClass`` and ``tearDownClass`` were each called twice for
  :class:`python:unittest.TestCase` tests, and ``tearDown`` ran after
  ``tearDownClass`` rather than before it.
- A fuzz worker crashed if it spent more than an hour shrinking a failure.
- Interrupting ``hypothesis fuzz`` could report a fatal error in whichever
  test was running at the time.
- Failures which no longer reproduce were kept in the database forever,
  instead of for eight days.
- Saving the same failure or covering example twice lost the details which
  the dashboard shows for it.
- Stopping a fuzz worker just as it finished shrinking a failure could lose
  that failure.
- Some workers were left with nothing to do when there were fewer tests than
  workers.
- The dashboard could crash when a browser tab disconnected at the wrong
  moment.
- A fuzz worker reported an error for any test which uses a function-scoped
  pytest fixture, the second time it switched to that test.

The ``fuzz`` extra now also requires the oldest versions of :pypi:`hypercorn`,
:pypi:`starlette` and :pypi:`trio` which the dashboard works with.

Using the ``hypofuzz`` :ref:`backend <alternative-backends>` without its
dependencies installed now suggests installing ``hypothesis[fuzz]``, and an
internal error no longer hides the original error when a backend fails to load.

It also fixes :class:`~hypothesis.database.BackgroundWriteDatabase` on
`Pyodide <https://pyodide.org>`__, where it previously raised an error because
there are no threads to write from. It now writes immediately instead.
