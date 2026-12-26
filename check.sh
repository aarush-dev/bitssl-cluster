#!/bin/bash
# Is this machine ready? Asks PyTorch about the GPU, so a broken nvidia-smi doesn't matter.
#   bash check.sh            quick check (about 20 s)
#   bash check.sh --bench    also times 60 real training steps of six runs and estimates the hours (about 20 min)
cd "$(dirname "$0")"; . ./env.sh
exec "$PY" check.py "$@"
