RELEASE_TYPE: minor

This release adds a ``--nopython`` option to :ref:`hypothesis fuzz <hypothesis-cli-fuzz>`,
which ignores the coverage of Python code so that only :func:`~hypothesis.event` and
:func:`~hypothesis.target` guide the fuzzer.  This is :ref:`useful when the code under test
is not running in the Python process <hypofuzz-nopython>`, such as a web service
tested over HTTP.
