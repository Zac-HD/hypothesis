#!/bin/bash
# usage: build_group.sh GROUP_NAME   (host side) -> image bench-GROUP_NAME
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; G="$1"; W="$H/work/$G"; mkdir -p "$W"
python3 -I -c "import gzip,json,sys; g=[g for g in json.load(gzip.open(sys.argv[1])) if g['name']==sys.argv[2]][0]; json.dump(g, open(sys.argv[3],'w'))" "$H/../data/groups.json.gz" "$G" "$W/group.json"
docker rm -f "build-$G" >/dev/null 2>&1 || true
docker run --name "build-$G" --memory 6g --pids-limit 2048 -v "$W/group.json:/bench/group.json:ro" -v "$H/build_group.py:/bench/build_group.py:ro" bench-base python /bench/build_group.py | tee "$W/build.log"
docker cp "build-$G:/bench/status" "$W/" >/dev/null
docker commit "build-$G" "bench-$G" >/dev/null && docker rm "build-$G" >/dev/null
docker images --format '{{.Repository}} {{.Size}}' "bench-$G"
