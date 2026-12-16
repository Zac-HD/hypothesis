#!/bin/bash
# usage: run_group.sh GROUP_NAME SEED [MAX_EXAMPLES] [PER_TEST_TIMEOUT_S] [JOBS] [SLUGS]  (host side; container has no network)
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; G="$1"; SEED="$2"; W="$H/work/$G"; mkdir -p "$W/out"
docker run --rm --network none --memory 10g --pids-limit 4096 -v "$W/group.json:/bench/group.json:ro" -v "$H/benchplugin.py:/bench/harness/benchplugin.py:ro" \
  -v "$H/run_group.py:/bench/harness/run_group.py:ro" -v "$W/out:/bench/out" "bench-$G" python /bench/harness/run_group.py "$SEED" "${3:-500}" "${4:-300}" "${5:-4}" ${6:+"$6"}
