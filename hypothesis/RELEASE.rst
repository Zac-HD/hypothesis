RELEASE_TYPE: patch

If a test fails with an argument from :func:`functions(..., pure=True)
<hypothesis.strategies.functions>`, we now show that function as a table of the calls
which were made to it, such as ``f=lambda x: {1: True, 2: False}[x]``, instead of
listing each call separately.
