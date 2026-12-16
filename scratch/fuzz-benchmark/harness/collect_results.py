# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Pack finished calibration runs from a work directory into results/.

usage: collect_results.py WORK_DIR RESULTS_DIR
"""

import gzip
import json
import sys
from pathlib import Path

work, results = Path(sys.argv[1]), Path(sys.argv[2])
results.mkdir(exist_ok=True)
for done in sorted(work.glob("*/done")):
    group = done.parent
    for seed_dir in sorted(group.glob("out/seed*")):
        records = "".join(
            json.dumps({"repo": p.stem.replace("__", "/", 1), **json.loads(line)})
            + "\n"
            for p in sorted(seed_dir.glob("*.jsonl"))
            for line in p.read_text().splitlines()
        ).encode()
        out = results / f"{group.name}.{seed_dir.name}.jsonl.gz"
        out.write_bytes(gzip.compress(records, mtime=0))
    status = []
    for p in sorted(group.glob("status/*.json")):
        st = json.loads(p.read_text())
        st["steps"] = {k: (rc, log[-300:]) for k, (rc, log) in st["steps"].items()}
        status.append(st)
    out = results / f"{group.name}.build.json.gz"
    out.write_bytes(gzip.compress(json.dumps(status, indent=1).encode(), mtime=0))
    print(group.name, len(status), "repos")
