# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""pytest plugin which logs what HypoFuzz saves to its database, and when.

HypoFuzz deletes corpus entries once it finds something better, so we couldn't
get these from the database afterwards.
"""

import base64
import json
import os
import time

from hypothesis.database import DirectoryBasedExampleDatabase

original_save = DirectoryBasedExampleDatabase.save
log = os.open(os.environ["FUZZ_BENCH_OUT"], os.O_WRONLY | os.O_APPEND | os.O_CREAT)


def kind_of(key):
    if key.endswith(b".hypofuzz.corpus"):
        return "corpus"
    if key.endswith(b".hypofuzz.reports"):
        return "report"
    if key.endswith(b".hypofuzz.fatal_failure"):
        return "failure"
    # Failures are saved where Hypothesis would look for them. Everything else is
    # HypoFuzz's own, or the database's list of keys at b".hypothesis-keys".
    if b"hypo" not in key:
        return "failure"
    return "other"


def save(self, key, value):
    kind = kind_of(key)
    data = base64.b64encode(value).decode() if kind in ("corpus", "report") else None
    # A single write, because other threads might be saving something too.
    os.write(log, json.dumps([time.time(), kind, data]).encode() + b"\n")
    original_save(self, key, value)


DirectoryBasedExampleDatabase.save = save
