#!/bin/bash
# Run on the offline machine, once. Unpacks Python and PyTorch from bundle/ into env/ (no internet, no root) and links the data.
set -euo pipefail
cd "$(dirname "$0")"
[ -f bundle/data/train_x80.npy ] || { echo "bundle/ is missing or incomplete. Run fetch.sh on a machine with internet and copy the folder here."; exit 1; }
ln -sfn bundle/data data
if [ -z "${BITSSL_PYTHON:-}" ]; then
  mkdir -p env
  [ -x env/python/bin/python3 ] || tar -xzf bundle/python.tar.gz -C env
  env/python/bin/python3 -m pip install --no-index --find-links bundle/wheels -r requirements.txt
fi
if ls /dev/nvidia[0-9]* >/dev/null 2>&1; then bash check.sh; else
  . ./env.sh; "$PY" -c "import torch, numpy; print('Installed: PyTorch', torch.__version__)"
  echo "No GPU on this machine (a login node?). With Slurm, next: bash slurm.sh test"
fi
