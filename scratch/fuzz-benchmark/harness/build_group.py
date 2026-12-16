# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Runs INSIDE a build container (network on, no credentials): fetch each repo at its commit and build its venv."""

import json
import os
import re
import subprocess
import time
from pathlib import Path

group = json.loads(Path("/bench/group.json").read_text())
FUZZ = [
    "black>=23.3.0",
    "click>=7.0",
    "hypercorn>=0.14.0",
    "libcst>=1.0.0",
    "psutil>=3.0.0",
    "rich>=9.0.0",
    "starlette>=0.16.0",
    "trio>=0.22.1",
    "watchdog>=4.0.0",
]
WHEEL = "/wheels/" + next(f for f in os.listdir("/wheels") if f.endswith(".whl"))
os.makedirs("/bench/status", exist_ok=True)


def sh(cmd, cwd=None, timeout=900, tail=3000):
    try:
        p = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
        return p.returncode, (p.stdout + p.stderr)[-tail:]
    except subprocess.TimeoutExpired:
        return 124, "timeout"


for d in group["repos"]:
    slug, t0 = d["slug"], time.time()
    src, env = f"/bench/repos/{slug}", f"/bench/envs/{slug}"
    st = {"repo": d["repo"], "steps": {}}
    if os.path.exists(f"/bench/status/{slug}.json"):
        continue
    os.makedirs(src, exist_ok=True)
    for name, cmd, cwd in [
        ("init", ["git", "init", "-q", "."], src),
        (
            "fetch",
            [
                "git",
                "fetch",
                "-q",
                "--depth",
                "1",
                f"https://github.com/{d['repo']}",
                d["commit"],
            ],
            src,
        ),
        ("checkout", ["git", "checkout", "-q", "FETCH_HEAD"], src),
        ("venv", ["uv", "venv", "-q", "-p", "3.12", env], None),
    ]:
        st["steps"][name] = sh(cmd, cwd)
        if st["steps"][name][0]:
            break
    else:
        py = f"{env}/bin/python"
        req = f"/bench/status/{slug}.req.txt"
        # GPU runtime libraries are several GB each and unused with CPU-only torch.
        d["requirements"] = [
            r for r in d["requirements"] if not re.match(r"(nvidia-|triton\b)", r, re.I)
        ]
        Path(req).write_text("\n".join(d["requirements"]) + "\n")
        rc, out = sh(
            [
                "uv",
                "pip",
                "install",
                "-q",
                "-p",
                py,
                "--no-deps",
                "--torch-backend",
                "cpu",
                "-r",
                req,
            ],
            timeout=1500,
        )
        st["steps"]["requirements"] = (rc, out)
        missing = []
        if (
            rc
        ):  # one bad pin should not sink the repo: install line by line and record what failed
            for line in d["requirements"]:
                if sh(
                    [
                        "uv",
                        "pip",
                        "install",
                        "-q",
                        "-p",
                        py,
                        "--no-deps",
                        "--torch-backend",
                        "cpu",
                        line,
                    ],
                    timeout=600,
                )[0]:
                    missing.append(line)
        st["missing_requirements"] = missing
        st["steps"]["hypothesis"] = sh(
            ["uv", "pip", "install", "-q", "-p", py, WHEEL, "pytest", *FUZZ]
        )
        if any(
            os.path.exists(f"{src}/{f}")
            for f in ("pyproject.toml", "setup.py", "setup.cfg")
        ):
            rc, out = sh(
                ["uv", "pip", "install", "-q", "-p", py, "--no-deps", "-e", src]
            )
            if rc:
                rc, out = sh(["uv", "pip", "install", "-q", "-p", py, "--no-deps", src])
            st["steps"]["self"] = (rc, out)
        files = sorted({n["id"].split("::")[0] for n in d["nodes"]})
        rc, out = sh(
            [
                py,
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-p",
                "no:cacheprovider",
                *files,
            ],
            cwd=src,
            timeout=600,
            tail=10**7,
        )
        collected = {l.strip() for l in out.splitlines() if "::" in l}
        st["steps"]["collect"] = (rc, out[-1500:])
        st["wanted"] = len(d["nodes"])
        st["collected"] = sum(
            1
            for n in d["nodes"]
            if n["id"] in collected
            or n["id"].split("[")[0] in {c.split("[")[0] for c in collected}
        )
    st["seconds"] = round(time.time() - t0, 1)
    Path(f"/bench/status/{slug}.json").write_text(json.dumps(st, indent=1))
    print(
        slug,
        "collected",
        st.get("collected"),
        "/",
        st.get("wanted"),
        "failed step:",
        next((k for k, v in st["steps"].items() if v[0]), None),
        f"{st['seconds']}s",
        flush=True,
    )
