RELEASE_TYPE: patch

:doc:`HypoFuzz </hypofuzz/index>` workers now save how many of their valid inputs hit
each behavior of a test, separately for inputs which were generated from scratch and
those which mutate a known input. Nothing shows this yet, but we plan to use it to
report how likely a random input is to reach each part of your code.
