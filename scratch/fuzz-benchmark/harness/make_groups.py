# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Group benchmark repos into containers of ~100 tests; owners stay together, splits stay apart."""

import collections
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

split_csv, corpus_db, out = sys.argv[1:4]
CAP, OWNER_CAP = 100, 10
rows = list(csv.DictReader(Path(split_csv).read_text().splitlines()))
con = sqlite3.connect(f"file:{corpus_db}?mode=ro", uri=True)
owner_n = collections.Counter(r["owner"] for r in rows)
repos = collections.defaultdict(lambda: {"nodes": []})
for r in rows:
    d = repos[r["repo"]]
    d.update(
        repo=r["repo"],
        owner=r["owner"],
        split=r["split"],
        commit=r["commit"],
        slug=re.sub(r"[^A-Za-z0-9_.-]", "_", r["repo"].replace("/", "__")),
    )
    d["nodes"].append(
        {
            "id": r["node_id"],
            "corpus_status": r["corpus_status"],
            "weight": round(min(1.0, OWNER_CAP / owner_n[r["owner"]]), 4),
        }
    )
for name, d in repos.items():
    req = con.execute(
        "select requirements from core_repository where full_name=?", (name,)
    ).fetchone()[0]
    d["requirements"] = [
        l.strip()
        for l in req.splitlines()
        if l.strip() and not re.match(r"(hypothesis|pip)==", l.strip())
    ]
groups = []
for split in ("train", "test"):
    owners = collections.defaultdict(list)
    for d in repos.values():
        if d["split"] == split:
            owners[d["owner"]].append(d)
    bins = []
    for _owner, ds in sorted(
        owners.items(), key=lambda kv: (-sum(len(d["nodes"]) for d in kv[1]), kv[0])
    ):
        n = sum(len(d["nodes"]) for d in ds)
        b = next((b for b in bins if b["n"] + n <= CAP), None)
        if b is None:
            b = {"n": 0, "repos": []}
            bins.append(b)
        b["n"] += n
        b["repos"] += ds
    for i, b in enumerate(bins):
        groups.append(
            {
                "name": f"{split}-{i:02d}",
                "split": split,
                "tests": b["n"],
                "repos": sorted(b["repos"], key=lambda d: d["repo"]),
            }
        )
Path(out).write_text(json.dumps(groups, indent=1))
for g in groups:
    print(
        g["name"],
        g["tests"],
        "tests",
        len(g["repos"]),
        "repos",
        "owners:",
        len({d["owner"] for d in g["repos"]}),
    )
