# This file is part of Hypothesis, which may be found at
# https://github.com/HypothesisWorks/hypothesis/
#
# Copyright the Hypothesis Authors.
# Individual contributors are listed in AUTHORS.rst and the git log.
#
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Fuzz one test, alone, and keep a record of what HypoFuzz found and when."""

import base64
import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

PLUGINS = Path(__file__).parent / "plugins"
STARTUP_TIMEOUT = 120
FUZZ = "from hypothesis.extra.cli import main; main()"


class BenchmarkError(Exception):
    pass


def environment(**variables):
    path = os.pathsep.join(filter(None, [str(PLUGINS), os.environ.get("PYTHONPATH")]))
    return {**os.environ, "PYTHONPATH": path, "PYTEST_TIMEOUT": "0", **variables}


def run_pytest(python, plugin, *args, cwd, timeout=None, **variables):
    """Run pytest with one of our plugins, and return the json which it saved."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp, "out.json")
        variables |= {
            "FUZZ_BENCH_OUT": str(out),
            "HYPOTHESIS_STORAGE_DIRECTORY": str(Path(tmp, "hypothesis")),
        }
        # Projects often set options like `-n auto` or `--cov`, which would hide
        # what we want to see.
        options = ["-p", plugin, "-p", "no:cacheprovider", "-o", "addopts="]
        try:
            process = subprocess.run(
                [python, "-m", "pytest", *options, *args],
                cwd=cwd,
                env=environment(**variables),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise BenchmarkError(f"pytest took more than {timeout} seconds") from None
        if not out.exists():
            raise BenchmarkError(f"pytest failed:\n{process.stdout[-2000:]}")
        return json.loads(out.read_text(encoding="utf-8"))


def collect(python, targets, *, cwd):
    """The root directory and ids of the Hypothesis tests in ``targets``."""
    result = run_pytest(
        python, "fuzz_bench_collect", "--collect-only", *targets, cwd=cwd
    )
    return result["rootdir"], result["nodeids"]


def _stop(process):
    for sig in (signal.SIGINT, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            pass
    process.wait()


def record(python, nodeid, *, seconds, cwd):
    """Fuzz one test for ``seconds``, not counting the time taken to start."""
    with tempfile.TemporaryDirectory() as tmp:
        log, output = Path(tmp, "log"), Path(tmp, "output")
        log.touch()
        options = ["--no-dashboard", "-n", "1", "--", "-p", "fuzz_bench_record"]
        with output.open("wb") as f:
            process = subprocess.Popen(
                [python, "-c", FUZZ, "fuzz", *options, nodeid],
                cwd=cwd,
                env=environment(
                    FUZZ_BENCH_OUT=str(log),
                    HYPOTHESIS_STORAGE_DIRECTORY=str(Path(tmp, "hypothesis")),
                ),
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                give_up_at = time.time() + STARTUP_TIMEOUT
                while not log.stat().st_size and process.poll() is None:
                    if time.time() > give_up_at:
                        break
                    time.sleep(0.05)
                try:
                    process.wait(seconds if log.stat().st_size else 0)
                except subprocess.TimeoutExpired:
                    pass
            finally:
                _stop(process)
        # we might have killed it while it was writing the last line
        lines = log.read_text(encoding="utf-8").split("\n")[:-1]
        if not lines:
            tail = output.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise BenchmarkError(f"never started fuzzing {nodeid}:\n{tail}")
    return parse_log([json.loads(line) for line in lines], seconds=seconds)


def parse_log(entries, *, seconds):
    start = min(when for when, _, _ in entries)
    corpus, reports, failed_at = [], {}, None
    for when, kind, data in sorted(entries, key=lambda entry: entry[0]):
        elapsed = when - start
        if elapsed > seconds:
            break
        if kind == "corpus":
            corpus.append([elapsed, data])
        elif kind == "report":
            report = json.loads(base64.b64decode(data))
            reports[max(report["timestamp"] - start, 0.0)] = {
                "elapsed_time": report["elapsed_time"],
                "behaviors": report["behaviors"],
                "inputs": sum(report["status_counts"].values()),
            }
        elif kind == "failure" and failed_at is None:
            failed_at = elapsed
    return {
        "seconds": seconds,
        "failed_at": failed_at,
        "corpus": corpus,
        "reports": [
            {"at": at, **report}
            for at, report in sorted(reports.items())
            if at <= seconds
        ],
    }
