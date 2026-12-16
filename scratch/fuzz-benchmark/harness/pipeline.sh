#!/bin/bash
# Build each group image, run the calibration seeds with no network, then delete the image to save disk. Resumable.
H="$(cd "$(dirname "$0")" && pwd)"; cd "$H"
for G in $(python3 -I -c "import gzip,json,sys; print(' '.join(g['name'] for g in json.load(gzip.open(sys.argv[1]))))" ../data/groups.json.gz); do
  [ -f "work/$G/done" ] && continue
  echo "=== $G build $(date +%T)"
  docker image inspect "bench-$G" >/dev/null 2>&1 || ./build_group.sh "$G" > "work/$G.build.out" 2>&1 || { echo "build failed: $G"; continue; }
  for SEED in 0 1; do
    echo "=== $G seed $SEED $(date +%T)"
    ./run_group.sh "$G" "$SEED" 500 300 4 > "work/$G.run$SEED.out" 2>&1 || echo "run failed: $G seed $SEED"
  done
  docker rmi -f "bench-$G" >/dev/null 2>&1; docker builder prune -af >/dev/null 2>&1
  touch "work/$G/done"; echo "=== $G finished $(date +%T); disk: $(df -h / | tail -1 | awk '{print $4}') free"
done
echo ALL-DONE
