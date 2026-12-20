#!/bin/bash
# Starts the v8 queue in the background (it keeps running when the terminal or your Mac is closed).
#   bash run_v8.sh v8smoke       # ~30 min, every new code path on a few images
#   bash run_v8.sh v8a,v8b       # T3, T4a, T2, then T5 (~13 A100 hours)
#   bash run_v8.sh v8c           # T4b, only after O.U. has approved the type descriptions (new bundle)
#   bash run_v8.sh list          # shows done / pending, runs nothing
# Finished jobs are skipped, training resumes from its last saved epoch, scoring from its last answered image.
# To stop after the current job: touch /workspace/v8_runs/STOP (delete it before restarting).
set -eu
W=/workspace; export HF_HOME=$W/hf; PY=/root/venv_mar/bin/python; PH=${1:-v8smoke}
mkdir -p $W/v8_runs
Q="$PY scripts/run_queue_v8.py --v7 $W/v8 --runs $W/v8_runs --v7runs $W/v7runs --images $W/images --variants $W/variants --py $PY --sys-py $PY --workers 8"
cd $W/v8
if [ "$PH" = list ]; then $Q --phases v8smoke,v8a,v8b,v8c --list; exit 0; fi
nohup $Q --phases $PH >> $W/v8_runs/queue.log 2>&1 &
echo "started phases $PH (process $!); follow with: tail -f $W/v8_runs/queue.log"
