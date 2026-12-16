# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import collections
import glob
import json
import os
import sys
from pathlib import Path

work, seed = sys.argv[1], sys.argv[2]
tot = collections.Counter()
rows = []
for gdir in sorted(glob.glob(f"{work}/*/")):
    gf = gdir + "group.json"
    if not os.path.exists(gf) or not os.path.isdir(f"{gdir}out/seed{seed}"):
        continue
    g = json.loads(Path(gf).read_text())
    for d in g["repos"]:
        want = {n["id"]: n for n in d["nodes"]}
        got = {}
        p = f"{gdir}out/seed{seed}/{d['slug']}.jsonl"
        if os.path.exists(p):
            for l in Path(p).read_text().splitlines():
                r = json.loads(l)
                got[r["node"]] = r
        for nid, n in want.items():
            r = got.get(nid) or {"outcome": "missing"}
            full = r.get("cases", 0) >= 450
            cls = (
                r["outcome"]
                if r["outcome"] != "passed"
                else ("passed" if r.get("cases", 0) > 0 else "passed-no-cases")
            )
            tot[(g["name"], cls)] += 1
            rows.append((g["name"], d["repo"], nid, n["corpus_status"], cls, r))
groups = sorted({k[0] for k in tot})
classes = sorted({k[1] for k in tot})
print(f"{'group':10s}" + "".join(f"{c:>17s}" for c in classes))
for gname in groups:
    print(f"{gname:10s}" + "".join(f"{tot[(gname, c)]:17d}" for c in classes))
print(
    "corpus status -> now:",
    collections.Counter((r[3], r[4]) for r in rows).most_common(),
)
bad = collections.Counter(
    (r[1], r[4], (r[5].get("error") or "")[:90].replace("\n", " "))
    for r in rows
    if r[4] not in ("passed",)
)
for k, v in bad.most_common(14):
    print(" ", v, k)
ok = [r[5] for r in rows if r[4] == "passed"]
if ok:
    import statistics as st

    print(
        "passed: median seconds",
        st.median(r["seconds"] for r in ok),
        "| median lines",
        st.median(r["lines"] for r in ok),
        "| new line at case>=10:",
        sum(r["last_new"] >= 10 for r in ok),
        "of",
        len(ok),
        "| zero non-test lines:",
        sum(r["lines"] == 0 for r in ok),
    )
