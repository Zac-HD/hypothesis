"""Select the candidate tests from the Hypothesis Corpus 2026.

usage: candidates.py data.db coverage_growth.csv candidates.json
"""

import collections
from pathlib import Path
import csv
import json
import sqlite3
import sys

corpus_db, growth_csv, out = sys.argv[1:4]
MAX_TESTS_PER_OWNER = 200
# Copies of another project's tests, or tests of vendored third-party code.
DROPPED_REPOS = {
    "JacobCoffee/cpython-shibuya",
    "Het-07/DalXchange",
    "EduRecommender/LearnMate",
    "aws-samples/aws-saas-factory-multi-tenant-data-pipeline",
    "RustPython/RustPython",
}

con = sqlite3.connect(f"file:{corpus_db}?mode=ro", uri=True)
growth = {int(r["node_id"]): r for r in csv.DictReader(Path(growth_csv).read_text().splitlines())}
rows = con.execute("""
    select n.id, r.full_name, m.generation_percent, r.stargazers_count
    from core_node n
    join core_repository r on r.id = n.repo_id
    left join node_aggregate_metrics m on m.node_id = n.id
    where n.canonical_parametrization and r.status = 'valid'
    """).fetchall()


def owner(row):
    return row[1].split("/")[0]


kept = [
    r
    for r in rows
    if r[0] in growth  # has per-test-case data, i.e. did not error or skip
    and r[2] is not None
    and 5 <= r[2] <= 90  # share of runtime spent generating inputs
    and int(growth[r[0]]["last_new_cov"]) >= 10  # new line at case >= 10
    and r[3] > 0  # at least one star
]
per_owner = collections.Counter(owner(r) for r in kept)
kept = [
    r
    for r in kept
    if per_owner[owner(r)] <= MAX_TESTS_PER_OWNER and r[1] not in DROPPED_REPOS
]
Path(out).write_text(json.dumps([{"repo": r[1], "id": r[0]} for r in kept]))
print(len(kept), "tests", len({r[1] for r in kept}), "repos")
