# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Summarise the two-seed calibration runs in results/.

usage: calibration.py GROUPS_JSON_GZ RESULTS_DIR [OUT_CSV_GZ]
"""

import collections
import csv
import gzip
import io
import json
import statistics
import sys
from pathlib import Path

groups = json.loads(gzip.decompress(Path(sys.argv[1]).read_bytes()))
results = Path(sys.argv[2])


def load(group, seed):
    p = results / f"{group}.seed{seed}.jsonl.gz"
    if not p.exists():
        return None
    lines = gzip.decompress(p.read_bytes()).decode().splitlines()
    return {(r["repo"], r["node"]): r for r in map(json.loads, lines)}


def classify(r):
    if r is None:
        return "missing"
    if r["outcome"] == "passed" and not r.get("cases"):
        return "no-cases"
    return r["outcome"]


rows = []
for g in groups:
    seeds = [load(g["name"], s) for s in (0, 1)]
    if None in seeds:
        print("no results yet:", g["name"])
        continue
    for d in g["repos"]:
        for n in d["nodes"]:
            a, b = (s.get((d["repo"], n["id"])) for s in seeds)
            ca, cb = classify(a), classify(b)
            ok = ca == cb == "passed"
            rows.append(
                {
                    "split": g["split"],
                    "group": g["name"],
                    "owner": d["owner"],
                    "repo": d["repo"],
                    "node": n["id"],
                    "weight": n["weight"],
                    "corpus_status": n["corpus_status"],
                    "seed0": ca,
                    "seed1": cb,
                    "verdict": "usable" if ok else ca if ca == cb else "flaky",
                    "lines0": a.get("lines") if a else None,
                    "lines1": b.get("lines") if b else None,
                    "last_new0": a.get("last_new") if a else None,
                    "last_new1": b.get("last_new") if b else None,
                    "seconds0": a.get("seconds") if a else None,
                    "seconds1": b.get("seconds") if b else None,
                    "error": ((a or {}).get("error") or (b or {}).get("error") or "")[
                        -200:
                    ],
                }
            )

if len(sys.argv) > 3:
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    Path(sys.argv[3]).write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))

verdicts = sorted({r["verdict"] for r in rows})
print(f"{'':10s}{'tests':>7s}" + "".join(f"{v:>14s}" for v in verdicts))
for key in ["train", "test", *sorted({r["group"] for r in rows})]:
    sel = [r for r in rows if key in (r["split"], r["group"])]
    c = collections.Counter(r["verdict"] for r in sel)
    print(f"{key:10s}{len(sel):7d}" + "".join(f"{c[v]:14d}" for v in verdicts))

print("\ncorpus status x verdict:")
for k, v in sorted(
    collections.Counter((r["corpus_status"], r["verdict"]) for r in rows).items()
):
    print(f"  {k[0]:8s}{k[1]:14s}{v:5d}")

print("\nunusable tests by repo:")
bad = collections.Counter(
    (r["repo"], r["verdict"]) for r in rows if r["verdict"] != "usable"
)
for (repo, v), n in bad.most_common():
    print(f"  {n:4d}  {v:13s}{repo}")

for split in ("train", "test"):
    ok = [r for r in rows if r["verdict"] == "usable" and r["split"] == split]
    alln = [r for r in rows if r["split"] == split]
    same = sum(r["lines0"] == r["lines1"] for r in ok)
    late = sum(min(r["last_new0"], r["last_new1"]) >= 10 for r in ok)
    late100 = sum(max(r["last_new0"], r["last_new1"]) >= 100 for r in ok)
    secs = [max(r["seconds0"], r["seconds1"]) for r in ok]
    print(
        f"\n{split}: {len(ok)} usable of {len(alln)} tests, "
        f"{len({r['repo'] for r in ok})} repos, {len({r['owner'] for r in ok})} owners"
    )
    print(
        f"  weight kept: {sum(r['weight'] for r in ok):.1f} of "
        f"{sum(r['weight'] for r in alln):.1f}"
    )
    print(f"  same final line count on both seeds: {same}")
    print(f"  new line at case >= 10 on both seeds: {late}")
    print(f"  new line at case >= 100 on either seed: {late100}")
    print(
        f"  seconds per 500 cases: median {statistics.median(secs):.1f}, "
        f"p90 {statistics.quantiles(secs, n=10)[-1]:.1f}, max {max(secs):.0f}"
    )
    print(f"  median lines: {statistics.median(r['lines0'] for r in ok)}")
