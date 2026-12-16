#!/bin/bash
# Build each group image, run the calibration seeds with no network, then delete the image to save disk.
# Resumable per seed. Usage: pipeline.sh [GROUP...]  (default: every group)
H="$(cd "$(dirname "$0")" && pwd)"; cd "$H"
GROUPS_="${*:-$(python3 -I -c "import gzip,json,sys; print(' '.join(g['name'] for g in json.load(gzip.open(sys.argv[1]))))" ../data/groups.json.gz)}"
for G in $GROUPS_; do
  [ -f "work/$G/done" ] && continue
  mkdir -p "work/$G"
  echo "=== $G build $(date +%T)"
  docker image inspect "bench-$G" >/dev/null 2>&1 || ./build_group.sh "$G" > "work/$G.build.out" 2>&1 || { echo "build failed: $G"; docker rm -f "build-$G" >/dev/null 2>&1; continue; }
  for SEED in 0 1; do
    [ -f "work/$G/seed$SEED.ok" ] && continue
    echo "=== $G seed $SEED $(date +%T)"
    ./run_group.sh "$G" "$SEED" 500 300 4 > "work/$G.run$SEED.out" 2>&1 && touch "work/$G/seed$SEED.ok" || echo "run failed: $G seed $SEED"
  done
  docker rmi -f "bench-$G" >/dev/null 2>&1; docker builder prune -af >/dev/null 2>&1
  [ -f "work/$G/seed0.ok" ] && [ -f "work/$G/seed1.ok" ] && touch "work/$G/done"
  echo "=== $G finished $(date +%T); disk: $(df -h / | tail -1 | awk '{print $4}') free"
done
echo BATCH-DONE
