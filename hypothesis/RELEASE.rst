RELEASE_TYPE: patch

This release fixes another batch of bugs, including a regression from
:ref:`version 6.179.0 <v6.179.0>`: :ref:`stateful tests <stateful>` ignored any
settings profile which was loaded after the first use of a ``TestCase`` attribute,
for example in the ``conftest.py`` file of another directory.

Failures which were hidden, or reported incorrectly:

- Rerunning a test method with :pypi:`pytest-rerunfailures` or :pypi:`pytest-repeat`
  always failed :obj:`HealthCheck.differing_executors
  <hypothesis.HealthCheck.differing_executors>`, instead of reporting the real result.
- We now shrink and report the arguments for errors from invalid calls to
  :func:`~hypothesis.strategies.randoms`, such as ``random.choice([])``.
- Dataclasses with an ``InitVar`` or ``ClassVar`` could raise an internal error
  instead of reporting the failing test case, or be shown with extra arguments.
- Instances of dataclasses and attrs classes from :func:`~hypothesis.strategies.builds`
  which were modified by a later part of the strategy were shown with their original
  values.
- Default factories of dataclasses and attrs classes from
  :func:`~hypothesis.strategies.from_type` could be shown as ``<factory>``, which is not
  valid code and so prevented us from writing a patch.
- Showing deeply nested objects, for example from a recursive strategy, took exponential
  time.  This could make tests appear to hang, especially with observability enabled.
- If shrinking was interrupted or ran out of time, we never resumed it and so kept
  reporting a test case which was more complicated than necessary.
- Members of enums which are also strings or integers, such as :class:`python:enum.StrEnum`,
  are now shown as valid code like ``Color.RED``, as for other enums.
- :class:`~python:unittest.mock.Mock` objects were shown as an empty string.
- :ref:`Observability <observability>` could fail a passing test which used an object
  with unset fields, or run out of memory for a :class:`~python:unittest.mock.Mock`.

:func:`~hypothesis.strategies.from_type` and :func:`~hypothesis.strategies.builds`:

- :func:`~hypothesis.strategies.from_type` raised an error for :pypi:`pydantic` models
  with a ``default_factory``, and passed an invalid value to :pypi:`msgspec` structs.
- Bounds from :pypi:`annotated-types` or :pypi:`pydantic` raised an error for optional
  types, such as ``Annotated[int | None, Gt(0)]``, and for ``Decimal``.
- If one annotation could not be resolved, for example due to an import inside
  ``if TYPE_CHECKING:``, we ignored the annotations of every other argument too.
- With ``from __future__ import annotations``, inherited dataclass fields could use the
  wrong type if the same name was defined in both modules, and
  :func:`~hypothesis.strategies.builds` did not support attrs classes.
- Dataclasses with an ``InitVar`` are now supported.

Filtering strategies:

- Filtering numbers or collections by a decorated function could use the logic of the
  original function, and so generate exactly the wrong values.
- Filtering :func:`~hypothesis.strategies.text` or :func:`~hypothesis.strategies.binary`
  with a fixed or large size by a method of a compiled regex often failed a health check,
  even if almost every string would match.

Extras:

- :func:`~hypothesis.extra.pandas.series` and :func:`~hypothesis.extra.pandas.data_frames`
  with ``dtype=str`` could raise an error with pandas 3 and :pypi:`pyarrow`.  They also
  converted ``None`` elements to the string ``"None"``, and out-of-bounds datetimes to an
  unrelated value; the latter is now an error.
- :func:`~hypothesis.strategies.from_type` for Numpy arrays now supports abstract scalar
  types like ``NDArray[np.floating[Any]]``, which could generate arrays of any dtype, and
  respects the number of dimensions in ``np.ndarray[tuple[int, int], ...]``.
- :func:`~hypothesis.extra.numpy.arrays` raised an error for ``datetime64[ns]`` and
  ``timedelta64[ns]`` arrays of elements from :func:`~hypothesis.strategies.datetimes`,
  :func:`~hypothesis.strategies.dates`, or :func:`~hypothesis.strategies.timedeltas`.
- :func:`~hypothesis.extra.django.from_form` generated invalid values for optional
  multiple-choice fields.  We now support Django's decimal fields without ``max_digits`` or
  ``decimal_places``, callable limits for validators, and minimum and maximum values for
  date and datetime fields.
- :ref:`The Ghostwriter <ghostwriter>` never ran the body of async functions, so the tests
  that it wrote could not fail.  It also raised an error, or wrote code which did, for
  arguments annotated with a ``TypedDict``, a type variable, a ``Literal`` enum member, or
  some unions.
- :doc:`HypoFuzz </hypofuzz/index>` reported false failures for test methods which use
  attributes set by ``setup_method()`` or an autouse fixture.
- ``hypothesis codemod`` now preserves Windows line endings, and exits with an error if it
  had to skip a file.

Finally, copied or pickled :obj:`~hypothesis.settings` objects now work, type-checkers accept
``suppress_health_check=list(HealthCheck)``, and several examples in our documentation which
did not work have been fixed.
