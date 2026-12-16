# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import csv
import json
import sqlite3
import sys

con = sqlite3.connect("file:" + sys.argv[1] + "?mode=ro", uri=True)
CP = [1, 10, 50, 100, 250, 500]


class N:
    __slots__ = (
        "cp",
        "first_fail",
        "fps",
        "last_new",
        "lines",
        "n",
        "new_fp_last",
        "valid",
    )

    def __init__(s):
        s.lines = set()
        s.fps = set()
        s.n = 0
        s.last_new = -1
        s.cp = {}
        s.valid = 0
        s.first_fail = None
        s.new_fp_last = -1


nodes = {}
cur = con.execute(
    "select node_id, test_case_number, coverage, data_status from runtime_test_case order by id"
)
for i, (nid, k, cov, st) in enumerate(cur):
    s = nodes.get(nid) or nodes.setdefault(nid, N())
    s.n += 1
    if st == 2:
        s.valid += 1
    if st == 3 and s.first_fail is None:
        s.first_fail = k
    if cov:
        h = hash(cov)
        if h not in s.fps:
            s.fps.add(h)
            s.new_fp_last = k
            new = {
                (fi, l)
                for fi, ls in json.loads(cov).items()
                if "/tests/" not in fi and "/test_" not in fi and "conftest" not in fi
                for l in ls
            } - s.lines
            if new:
                s.lines |= new
                s.last_new = k
    if s.n in CP:
        s.cp[s.n] = len(s.lines)
    if i % 2000000 == 0:
        print(i, len(nodes), file=sys.stderr, flush=True)
with open(sys.argv[2], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "node_id",
            "n",
            "valid",
            "first_fail",
            "nontest_lines",
            "last_new_cov",
            "n_fps",
            "last_new_fp",
        ]
        + [f"cov{c}" for c in CP]
    )
    for nid, s in nodes.items():
        w.writerow(
            [
                nid,
                s.n,
                s.valid,
                s.first_fail,
                len(s.lines),
                s.last_new,
                len(s.fps),
                s.new_fp_last,
            ]
            + [s.cp.get(c, "") for c in CP]
        )
