#!/bin/bash
# waits for my running pilot, then starts the initial-spread pilot (one GPU process at a time)
export OMP_NUM_THREADS=2 TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1
while pgrep -f 'pilots/pilot.py' >/dev/null; do sleep 5; done
exec ../../.venv/bin/python pilots/pilot2.py p3_N200_spread 200 6 150 '0.01,0,inf,0;0.01,0,inf,0.141;0.01,0,inf,0.4;0.01,0,inf,1.0;0.003,0,inf,0.4'
