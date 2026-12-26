RELEASE_TYPE: patch

When a test is :doc:`flaky </tutorial/flaky>`, we now list any global state which
changed while Hypothesis was running it. This includes global variables in the same
module, attributes of ``self``, functions decorated with
:func:`python:functools.lru_cache`, and environment variables.
