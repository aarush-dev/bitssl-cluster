# The Python to use: BITSSL_PYTHON if you set it (your own environment with PyTorch), else the one setup.sh made.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${BITSSL_PYTHON:-$ROOT/env/python/bin/python3}"
[ -x "$(command -v "$PY")" ] || { echo "No Python at $PY. Run: bash slurm.sh setup"; exit 1; }
export PYTHONNOUSERSITE=1
