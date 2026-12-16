RELEASE_TYPE: minor

This release fixes another batch of bugs, including two regressions
in :ref:`version 6.177.0 <v6.177.0>`.

A failing test could report ``FlakyStrategyDefinition`` instead of the failure,
if a strategy like ``text() | sampled_from(MyStrEnum)`` generated an instance
of a subclass of ``str``, ``bytes``, or ``int``.  Shrinking could also take
a very long time for failures involving
:func:`~hypothesis.strategies.sampled_from` with a large ``range()``.

Regressions:

- :func:`~hypothesis.strategies.binary` and :func:`~hypothesis.strategies.text`
  with a very large ``min_size`` took seconds or minutes to fail a health check.
- :func:`~hypothesis.extra.numpy.arrays` raised an error if the ``elements``
  strategy was explicitly cast to the array dtype with a loss of precision,
  such as ``floats().map(np.float32)``.

Strategies which could generate values they should not have, or could not
generate values they should have:

- :func:`~hypothesis.strategies.decimals` with both ``min_value`` and
  ``max_value`` could generate values outside those bounds.
- Filtering :func:`~hypothesis.strategies.floats` by a comparison to a number
  which is not exactly a float, such as ``Fraction(1, 3)`` or ``2**53 + 1``,
  could allow the nearest float on the wrong side of it.  Comparisons to
  infinity could allow ``nan``, or raise an error.
- Filtering :func:`~hypothesis.strategies.integers` by a comparison to an
  integral float or fraction, such as ``lambda x: x >= 3.0``, raised an error.
- Filtering a mapped :func:`~hypothesis.strategies.lists` by length, such as
  ``lists(...).map(str).filter(lambda s: len(s) == 3)``, could be unsatisfiable
  if the mapped length was not that of the list.  Such filters on
  :func:`~hypothesis.strategies.sets` or :func:`~hypothesis.strategies.dictionaries`
  which also used set or dict methods raised an error.
- ``.filter(bool)`` raised an error for collections which are always empty,
  such as ``binary(max_size=0)``, and for
  :func:`~hypothesis.strategies.lists` with ``max_size=2``.
- ``floats(min_value=math.inf).filter(math.isfinite)`` raised an error.
- ``.filter(pattern.split)`` excluded the empty string.
- :func:`~hypothesis.strategies.from_regex` could generate characters outside
  of the ``alphabet`` for a case-insensitive character class containing ``İ``,
  and raised an error for bytes patterns with an optional character class
  that matches nothing.
- Filtering timezone-aware :func:`~hypothesis.strategies.datetimes` by a
  comparison to an aware datetime could generate values which did not satisfy
  the filter, or never generate values which did, near a change of UTC offset.
  It also raised an error if the ``timezones`` strategy could generate ``None``.
- :func:`~hypothesis.strategies.datetimes` with an aware ``min_value`` or
  ``max_value`` inside a DST fold could never generate some values within
  the bounds.  Aware bounds very close to ``datetime.min`` or ``datetime.max``
  could raise an error with :pypi:`pytz` timezones, or wrongly be unsatisfiable.
- :func:`~hypothesis.strategies.datetimes` never targeted DST transitions
  for :pypi:`python-dateutil` timezones.
- :func:`~hypothesis.extra.pandas.indexes` and unique columns of
  :func:`~hypothesis.extra.pandas.data_frames` could contain several ``NaN``
  or ``NaT`` values when ``unique=True``.
- :func:`~hypothesis.extra.pandas.data_frames` gave ``object`` dtype to columns
  without a ``dtype`` or a ``fill``, instead of inferring it from the elements.
- :func:`~hypothesis.extra.pandas.indexes` raised an error for nullable
  integer dtypes such as ``"Int64"``.
- :func:`~hypothesis.extra.lark.from_lark` raised an error if the ``alphabet``
  excluded an ignored terminal.

And other fixes:

- Suppressing :obj:`HealthCheck.return_value <hypothesis.HealthCheck.return_value>`
  or :obj:`HealthCheck.not_a_test_method <hypothesis.HealthCheck.not_a_test_method>`
  is deprecated and was documented as having no effect, but allowed for example
  a generator test to pass without running its body.  These are now always
  errors.
- |Verbosity| members are hashable again.
- Subclasses of a :class:`~hypothesis.stateful.RuleBasedStateMachine` now
  inherit the |@settings| of their parent, and can be decorated with their own.
- The ``hypothesis codemod`` for :func:`~hypothesis.strategies.characters`
  dropped ``blacklist_categories`` when ``whitelist_categories=None``, and the
  command raised an error for a directory without any Python files.
- :func:`~hypothesis.extra.numpy.arrays` with a negative ``shape``, and
  :func:`~hypothesis.extra.numpy.integer_array_indices` with a ``dtype`` too
  small for the ``shape``, now raise ``InvalidArgument``.
- Patches which add an |@example| to a test method no longer add trailing
  whitespace to blank lines.
- :func:`~hypothesis.extra.django.from_field` now supports
  ``PositiveBigIntegerField``.
