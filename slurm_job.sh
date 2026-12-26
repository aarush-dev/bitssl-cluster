#!/bin/bash
# What each Slurm job runs, on the GPU machine. Submitted by slurm.sh.
. ./env.sh && bash check.sh && exec "$PY" run.py "${PHASE:-all}" >> runs/queue.log 2>&1
