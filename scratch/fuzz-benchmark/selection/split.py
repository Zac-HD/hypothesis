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
import csv
import hashlib
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

con = sqlite3.connect("file:" + sys.argv[1] + "?mode=ro", uri=True)
g = {
    int(r["node_id"]): r
    for r in csv.DictReader(Path(sys.argv[2]).read_text().splitlines())
}
ids = {d["id"] for d in json.loads(Path(sys.argv[3]).read_text())}
rows = [
    r
    for r in con.execute(
        """select n.id, r.full_name, r.stargazers_count, s.execution_time, m.percent_invalid, m.median_execution_time, m.median_choices_size,
 m.generation_percent, s.status, n.node_id, n.source_code, r.commit_hash, n.is_stateful
 from core_node n join core_repository r on r.id=n.repo_id join runtime_summary s on s.node_id=n.id left join node_aggregate_metrics m on m.node_id=n.id
 where n.canonical_parametrization and r.status='valid'"""
    )
    if r[0] in ids
]
I = lambda x: int(x) if x not in ("", None) else 0
own = lambda r: r[1].split("/")[0]
by = collections.defaultdict(list)
for r in rows:
    by[own(r)].append(r)
SALT = "hypothesis-corpus-2026-split-v1"
hsh = lambda o: hashlib.sha256((SALT + o).encode()).hexdigest()


def stratum(o):
    rs = by[o]
    n = len(rs)
    size = "1" if n == 1 else "2-5" if n <= 5 else "6-20" if n <= 20 else "21+"
    return (size, any(r[8] == "failed" for r in rs), max(r[2] for r in rs) >= 10)


strata = collections.defaultdict(list)
for o in by:
    strata[stratum(o)].append(o)
split = {}
carry = 0
for key in sorted(strata):
    os_ = strata[key]
    if key[0] == "21+":
        os_ = sorted(os_, key=lambda o: -len(by[o]))
    else:
        os_ = sorted(os_, key=hsh)
    for i, o in enumerate(os_):
        if key[0] == "21+":
            continue
        split[o] = "train" if (i + carry) % 2 == 0 else "test"
    if key[0] != "21+":
        carry += len(os_)
big = sorted([o for o in by if len(by[o]) > 20], key=lambda o: -len(by[o]))
tot = {"train": 0, "test": 0}
for o in big:  # greedy: largest owners go to whichever side has fewer big-owner tests
    s = min(tot, key=lambda k: (tot[k], k != "train"))
    split[o] = s
    tot[s] += len(by[o])
print("big owners:", [(o, len(by[o]), split[o]) for o in big])


def q(xs, p=0.5):
    return float(np.quantile(xs, p))


print(f"\n{'':38s}{'train':>10s}{'test':>10s}")


def line(name, f, fmt="{:.0f}"):
    print(
        f"{name:38s}"
        + "".join(
            f"{fmt.format(f([r for r in rows if split[own(r)] == s])):>10s}"
            for s in ("train", "test")
        )
    )


line("tests", len)
line("repos", lambda rs: len({r[1] for r in rs}))
line("owners", lambda rs: len({own(r) for r in rs}))
line(
    "one-test repos",
    lambda rs: sum(1 for v in collections.Counter(r[1] for r in rs).values() if v == 1),
)
line(
    "tests from owners with >20 tests",
    lambda rs: sum(1 for r in rs if len(by[own(r)]) > 20),
)
line("failing tests", lambda rs: sum(r[8] == "failed" for r in rs))
line(
    "repos with a failing test", lambda rs: len({r[1] for r in rs if r[8] == "failed"})
)
line("stateful tests", lambda rs: sum(bool(r[12]) for r in rs))
line("repos with 10+ stars", lambda rs: len({r[1] for r in rs if r[2] >= 10}))
line("repos with 100+ stars", lambda rs: len({r[1] for r in rs if r[2] >= 100}))
line("median wall time (s)", lambda rs: q([r[3] or 0 for r in rs]), "{:.1f}")
line(
    "median exec per case (ms)",
    lambda rs: q([(r[5] or 0) * 1000 for r in rs]),
    "{:.2f}",
)
line("median % time in generation", lambda rs: q([r[7] for r in rs]))
line("median choices", lambda rs: q([r[6] or 0 for r in rs]))
line(
    "median non-test lines covered",
    lambda rs: q([I(g[r[0]]["nontest_lines"]) for r in rs]),
)
line(
    "median last new-line case", lambda rs: q([I(g[r[0]]["last_new_cov"]) for r in rs])
)
line(
    "% new line after case 100",
    lambda rs: 100 * np.mean([I(g[r[0]]["last_new_cov"]) >= 100 for r in rs]),
)
line(
    "% growth>=5% (case 100->500)",
    lambda rs: 100
    * np.mean(
        [I(g[r[0]]["cov500"]) / max(1, I(g[r[0]]["cov100"])) >= 1.05 for r in rs]
    ),
)
line("% rejecting no inputs", lambda rs: 100 * np.mean([(r[4] or 0) == 0 for r in rs]))
line(
    "% slow",
    lambda rs: 100 * np.mean([(r[5] or 0) > 0.05 or (r[3] or 0) > 120 for r in rs]),
)
for cap in (5, 10, 20):
    line(
        f"tests if capped at {cap} per owner",
        lambda rs, cap=cap: sum(
            min(cap, v) for v in collections.Counter(own(r) for r in rs).values()
        ),
    )
# leakage check: identical test bodies or same file+name across the split
norm = lambda s: hashlib.md5(
    re.sub(r"\s+", "", re.sub(r"#.*", "", s or "")).encode()
).hexdigest()
wb = collections.defaultdict(set)
wi = collections.defaultdict(set)
for r in rows:
    if len(re.sub(r"\s+", "", r[10] or "")) >= 120:
        wb[norm(r[10])].add(split[own(r)])
    wi["/".join(r[9].split("[")[0].split("/")[-2:])].add((split[own(r)], own(r)))
print(
    "\nidentical test bodies on both sides:",
    sum(1 for v in wb.values() if len(v) > 1),
    "| same dir/file::test on both sides:",
    sum(1 for v in wi.values() if len({s for s, _ in v}) > 1),
)
with open(sys.argv[4], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        ["split", "owner", "repo", "commit", "node_id", "corpus_status", "stars"]
    )
    for r in sorted(rows, key=lambda r: (split[own(r)], r[1], r[9])):
        w.writerow([split[own(r)], own(r), r[1], r[11], r[9], r[8], r[2]])
print(
    "largest owners per side:",
    {
        s: sorted(((len(by[o]), o) for o in by if split[o] == s), reverse=True)[:6]
        for s in ("train", "test")
    },
)
print("\nper-owner medians (each owner counts once):")


def oline(name, f):
    out = []
    for s in ("train", "test"):
        out.append(
            np.median([np.median([f(r) for r in by[o]]) for o in by if split[o] == s])
        )
    print(f"{name:38s}{out[0]:10.3g}{out[1]:10.3g}")


oline("wall time (s)", lambda r: r[3] or 0)
oline("exec per case (ms)", lambda r: (r[5] or 0) * 1000)
oline("% time in generation", lambda r: r[7])
oline("choices", lambda r: r[6] or 0)
oline("non-test lines covered", lambda r: I(g[r[0]]["nontest_lines"]))
oline("last new-line case", lambda r: I(g[r[0]]["last_new_cov"]))
oline("% rejected", lambda r: r[4] or 0)
