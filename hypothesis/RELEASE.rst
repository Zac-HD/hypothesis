RELEASE_TYPE: minor

If a test case kills the Python process, for example with a segfault in a native
extension, Hypothesis now remembers it.  The next time you run that test, we replay
and shrink the crash in child processes, and report the minimal failing test case
as a ``ProcessCrash`` error.

This is not supported on Windows, and requires a :obj:`~hypothesis.settings.database`,
which is disabled by default in CI.
