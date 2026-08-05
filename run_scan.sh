#!/usr/bin/env bash
set -u

# worker count; leaves two cores for the OS, the auto-merger, and progress viewing
NPROC="${NPROC:-22}"

cd "$(dirname "$0")"

# one thread per worker: xgboost and the BLAS both oversubscribe and stall otherwise
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python3 scan_jobs.py --count

# auto-merge every 3 minutes so completed configs appear as loadable pickles on their own
( while :; do sleep 180; python3 merge_shards.py >/dev/null 2>&1; done ) &
MERGE_PID=$!
trap 'kill "$MERGE_PID" 2>/dev/null' EXIT

echo "launching on $NPROC workers (low B first, B=10000 last)"
echo "watch progress:  python3 scan_progress.py        (one-shot)"
echo "         live:   watch -n 15 python3 scan_progress.py"
echo "re-running this script resumes from checkpoints; finished shards are skipped"

# background-ascending job list piped into a fixed-width worker pool
python3 scan_jobs.py | xargs -P "$NPROC" -I CMD bash -c CMD

# final merge once everything is done, then stop the auto-merger
kill "$MERGE_PID" 2>/dev/null
python3 merge_shards.py
echo
python3 scan_jobs.py --count
