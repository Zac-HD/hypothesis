RELEASE_TYPE: minor

The :doc:`HypoFuzz </hypofuzz/index>` dashboard now shows what you gain by fuzzing, instead
of only running Hypothesis for longer.  The coverage graph for each test includes an
estimate of what we would have covered without mutating earlier inputs.  Once we're
confident that it would take at least twice as long to cover as many branches that way,
we also show how much longer, for each test and overall.

This release also fixes the coverage graph sometimes still showing the lines for each
worker, after switching from the "Separate" view to another.
