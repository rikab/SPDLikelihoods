#!/usr/bin/env bash
set -u

# worker count
NPROC="${NPROC:-22}"
SPLITS="0.45 0.75 0.9 optimal"

cd "$(dirname "$0")"

# one thread per worker
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# fitted constant and optimal test fractions, reusing saved fit toys
python3 fit_test_fraction.py

# pending work per split
for split in $SPLITS; do
    echo "split $split: $(SCAN_SPLIT=$split python3 scan_jobs.py --count)"
done

# auto-merge every split every 3 minutes
( while :; do sleep 180; for split in $SPLITS; do SCAN_SPLIT=$split python3 merge_shards.py >/dev/null 2>&1; done; done ) &
MERGE_PID=$!
trap 'kill "$MERGE_PID" 2>/dev/null' EXIT

# every split's jobs in one pool, background-ascending so B=10000 runs last
for split in $SPLITS; do
    SCAN_SPLIT=$split python3 scan_jobs.py
done | awk '{for (i = 1; i <= NF; i++) if ($i == "--background") print $(i + 1) "\t" $0}' | sort -g -s -k1,1 | cut -f2- | xargs -P "$NPROC" -I CMD bash -c CMD

# final merge and counts
kill "$MERGE_PID" 2>/dev/null
for split in $SPLITS; do
    SCAN_SPLIT=$split python3 merge_shards.py
    echo "split $split: $(SCAN_SPLIT=$split python3 scan_jobs.py --count)"
done
