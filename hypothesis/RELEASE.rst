RELEASE_TYPE: patch

This patch fixes |settings.derandomize|, which is the default in CI, generating
different test cases depending on which local modules had already been imported,
for example by other tests (:issue:`5110`). We now only use constants from the local
modules that your test module imports, directly or indirectly, with a top-level
``import`` statement.
