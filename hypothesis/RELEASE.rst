RELEASE_TYPE: patch

This patch fixes a regression from :ref:`version 6.179.0 <v6.179.0>`, where
:ref:`stateful tests <stateful>` ignored any settings profile loaded after the first
use of a ``TestCase`` attribute, and many other bugs.

Running tests and reporting failures:

- Rerunning a test method with :pypi:`pytest-rerunfailures` or :pypi:`pytest-repeat`
  failed a health check instead of reporting the real result.
- If shrinking was interrupted or ran out of time, later runs did not resume it.
- Showing deeply nested objects took exponential time, so tests could appear to hang.
- Errors from invalid calls to :func:`~hypothesis.strategies.randoms`, such as
  ``random.choice([])``, were not shrunk or reported with their arguments.
- Failing test cases now show valid code for default factories, and for members of
  enums like :class:`python:enum.StrEnum`; and the repr of
  :class:`~python:unittest.mock.Mock` objects.  Dataclasses with an ``InitVar`` or
  ``ClassVar`` no longer raise an internal error.
- :ref:`Observability <observability>` could fail a passing test which used an object
  with unset fields, or run out of memory for a :class:`~python:unittest.mock.Mock`.

Strategies:

- :func:`~hypothesis.strategies.from_type` now supports default factories of
  :pypi:`pydantic` models and :pypi:`msgspec` structs, dataclasses with an ``InitVar``,
  and :pypi:`annotated-types` bounds on ``Decimal`` or optional types.
- :func:`~hypothesis.strategies.from_type` and :func:`~hypothesis.strategies.builds`
  ignored every annotation if one could not be resolved, for example due to an import
  inside ``if TYPE_CHECKING:``.  :func:`~hypothesis.strategies.builds` also did not
  support attrs classes which use ``from __future__ import annotations``.
- Filtering by a decorated function could generate exactly the wrong values.
- Filtering long or fixed-size :func:`~hypothesis.strategies.text` or
  :func:`~hypothesis.strategies.binary` by a regex method often failed a health check.

Extras:

- :func:`~hypothesis.extra.pandas.series` and :func:`~hypothesis.extra.pandas.data_frames`
  could raise an error for ``dtype=str`` with :pypi:`pyarrow`, and converted ``None`` to
  ``"None"``.  :class:`python:datetime.datetime` elements which are out of bounds for the
  dtype are now an error, instead of becoming an unrelated value.
- :func:`~hypothesis.extra.numpy.arrays` of ``datetime64[ns]`` or ``timedelta64[ns]`` now
  accept elements from :func:`~hypothesis.strategies.datetimes` and similar strategies,
  and :func:`~hypothesis.strategies.from_type` respects abstract dtypes and the number of
  dimensions in array annotations.
- :func:`~hypothesis.extra.django.from_form` generated invalid values for optional
  multiple-choice fields, and raised an error for decimal fields without ``max_digits``
  or ``decimal_places``, and for validators with a callable limit.
- :ref:`The Ghostwriter <ghostwriter>` wrote tests of async functions which could not
  fail, and code which did not work for many ``TypedDict``, type variable, enum
  ``Literal``, and union annotations.
- :doc:`HypoFuzz </hypofuzz/index>` reported false failures for test methods which use
  attributes set by ``setup_method()`` or an autouse fixture.
- ``hypothesis codemod`` preserves Windows line endings, and exits with an error if it
  skipped a file.

Copied or pickled :obj:`~hypothesis.settings` now work, and type-checkers accept
``suppress_health_check=list(HealthCheck)``.
