# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""pytest plugin which saves the ids of the Hypothesis tests that pytest collects."""

import json
import os
from pathlib import Path

from hypothesis import is_hypothesis_test


def pytest_collection_finish(session):
    result = {
        "rootdir": str(session.config.rootpath),
        "nodeids": [
            item.nodeid
            for item in session.items
            if is_hypothesis_test(getattr(item, "obj", None))
        ],
    }
    Path(os.environ["FUZZ_BENCH_OUT"]).write_text(json.dumps(result), encoding="utf-8")
