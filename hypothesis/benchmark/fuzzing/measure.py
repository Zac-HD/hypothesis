# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Find which branches a recorded run covered, and when it first covered each.

We replay each corpus with the version of Hypothesis which recorded it, because
the same choices can mean something else to another version's strategies. But we
use the same tracer for all of them, and only count branches in ``sources``.
"""

import json
import tempfile
from pathlib import Path

from record import BenchmarkError, run_pytest


def measure(python, nodeid, corpus, *, sources, cwd, timeout=1800):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, "corpus.json")
        path.write_text(json.dumps(corpus), encoding="utf-8")
        result = run_pytest(
            python,
            "fuzz_bench_measure",
            nodeid,
            cwd=cwd,
            timeout=timeout,
            FUZZ_BENCH_CORPUS=str(path),
            FUZZ_BENCH_SOURCES=json.dumps([str(Path(p).resolve()) for p in sources]),
        )
    if result["replayed"] < result["entries"]:
        raise BenchmarkError(
            f"only replayed {result['replayed']} of {result['entries']} inputs"
        )
    return result["branches"]
