# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Runs INSIDE a run container (no network): run every benchmark test of the group once, one process per test."""

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

seed, max_examples, timeout, jobs = (
    sys.argv[1],
    sys.argv[2],
    int(sys.argv[3]),
    int(sys.argv[4]),
)
only = set(sys.argv[5].split(",")) if len(sys.argv) > 5 else None
group = json.loads(Path("/bench/group.json").read_text())
out_dir = f"/bench/out/seed{seed}"
os.makedirs(out_dir, exist_ok=True)
lock = threading.Lock()


def run_node(task):
    d, n = task
    slug = d["slug"]
    src, py, out = (
        f"/bench/repos/{slug}",
        f"/bench/envs/{slug}/bin/python",
        f"{out_dir}/{slug}.jsonl",
    )
    part = f"/tmp/part-{threading.get_ident()}-{time.monotonic_ns()}.jsonl"
    env = dict(
        os.environ,
        BENCH_OUT=part,
        BENCH_MAX_EXAMPLES=max_examples,
        PYTHONPATH="/bench/harness",
        PYTHONHASHSEED="0",
        HOME="/tmp",
    )
    t0 = time.time()
    if not os.path.exists(py):  # the build never produced an environment
        rec = {"node": n["id"], "outcome": "setup-failed", "error": "no environment"}
        with lock, open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return
    try:
        p = subprocess.run(
            [
                py,
                "-m",
                "pytest",
                "-q",
                "-x",
                "-p",
                "benchplugin",
                "-p",
                "no:cacheprovider",
                f"--hypothesis-seed={seed}",
                n["id"],
            ],
            cwd=src,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        rc, tail = p.returncode, (p.stdout + p.stderr)[-600:]
    except subprocess.TimeoutExpired:
        rc, tail = 124, "timeout"
    lines = Path(part).read_text() if os.path.exists(part) else ""
    # pytest reports ids relative to its rootdir, which is not always the repo root
    lines = "".join(
        json.dumps({**json.loads(line), "node": n["id"]}) + "\n"
        for line in lines.splitlines()
    )
    if not lines:  # the test never reached its call phase
        lines = (
            json.dumps(
                {
                    "node": n["id"],
                    "outcome": "timeout" if rc == 124 else "error",
                    "error": tail,
                    "seconds": round(time.time() - t0, 2),
                }
            )
            + "\n"
        )
    with lock, open(out, "a") as f:
        f.write(lines)


repos = [d for d in group["repos"] if only is None or d["slug"] in only]
for d in repos:
    if os.path.exists(f"{out_dir}/{d['slug']}.jsonl"):
        os.remove(f"{out_dir}/{d['slug']}.jsonl")
with ThreadPoolExecutor(jobs) as ex:
    list(ex.map(run_node, [(d, n) for d in repos for n in d["nodes"]]))
print("done", group["name"], "seed", seed, flush=True)
