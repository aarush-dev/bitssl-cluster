#!/bin/bash
# What a Slurm job runs, on the GPU machine. Submitted by slurm.sh.
. ./env.sh || exit 1
echo "Job $SLURM_JOB_ID on $(hostname), $(date)"
if [ "$DO" = bench ]; then exec "$PY" -u check.py --bench; fi
"$PY" -u check.py && exec "$PY" run.py "${DO:-all}" >> runs/queue.log 2>&1
