#!/usr/bin/env bash
set -u

cd "$(dirname "$0")"

# worker count, load, and free memory
workers=$(ps -eo args | grep '[r]un_toys.py --mode' | grep -v 'bash -c' | wc -l)
load=$(cut -d' ' -f1 /proc/loadavg)
mem=$(free -g | awk 'NR==2{print $7}')

if [ "$workers" -gt 0 ]; then
  echo "RUNNING: $workers workers, load $load, ${mem}GB free"
else
  echo "NOT RUNNING (0 workers)"
fi
echo

# which C values the live workers are on, so you can tell which run this is
ps -eo args | grep '[r]un_toys.py --mode' | grep -oE '\-\-C [0-9.]+' | sort | uniq -c | sed 's/^/  on /'
echo

# per-config progress table
python3 scan_progress.py
