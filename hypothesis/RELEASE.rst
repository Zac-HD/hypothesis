RELEASE_TYPE: patch

:doc:`HypoFuzz </hypofuzz/index>` now mutates inputs along the structure of
your strategies, instead of splicing together two earlier inputs at arbitrary
points. It can replace one part of an input with the matching part of another,
remove, repeat, or reorder the elements of a list or the steps of a state
machine, make small changes to a single value, and draw one part of an
input afresh while keeping the rest.
