RELEASE_TYPE: minor

The :doc:`HypoFuzz </hypofuzz/index>` dashboard now shows how much more efficient fuzzing
is than only running Hypothesis for longer, for each test and overall.  The coverage graph
for each test also includes an estimate of what we would have covered without mutating
earlier inputs.

This release also fixes the coverage graph sometimes still showing the lines for each
worker, after switching from the "Separate" view to another.
