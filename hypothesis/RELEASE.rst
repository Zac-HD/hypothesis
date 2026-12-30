RELEASE_TYPE: patch

:doc:`HypoFuzz </hypofuzz/index>` workers now save how many of their valid inputs hit
each behavior of a test, separately for inputs which were generated from scratch and
those which mutate a known input. Nothing shows this yet, but we plan to use it to
report how likely a random input is to reach each part of your code.

This release also makes Hypothesis much more likely to generate |st.dictionaries|
with several equal values, and collections which share a key or unique element with
another collection.  These have been rare since :ref:`version 6.170.1 <v6.170.1>`.
