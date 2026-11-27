RELEASE_TYPE: patch

This patch reduces the overhead of |Phase.explain| and of collecting coverage for :ref:`observability <observability>` on Python 3.12 and later, by tracing each line and branch only once per test case instead of every time it runs (:issue:`3781`).  This is most noticeable for tests which spend their time in loops, and on Python 3.14 or later.
