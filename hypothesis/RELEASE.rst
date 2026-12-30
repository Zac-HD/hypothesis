RELEASE_TYPE: minor

The :doc:`HypoFuzz </hypofuzz/index>` dashboard now shows what you gain by fuzzing, instead
of only running Hypothesis for longer.  The coverage graph for each test includes an
estimate of :ref:`what random inputs alone would have covered <hypofuzz-random-coverage>`.
Once we're confident that those would take at least twice as long to find similar coverage,
we also show how much longer, for each test and overall.

This release also fixes the coverage graph sometimes still showing the lines for each
worker, after switching from the "Separate" view to another.
