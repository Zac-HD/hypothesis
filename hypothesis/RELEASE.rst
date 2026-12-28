RELEASE_TYPE: patch

:doc:`HypoFuzz <hypofuzz/index>` now finds new behaviors a little sooner, by
forecasting which tests still have more to discover.  The dashboard also estimates
how much longer you would have to fuzz each test to find something new.

For tests with very many combinations of behaviors, HypoFuzz now only saves the
smallest input for each behavior once it has found a thousand combinations.
