#!/bin/bash
# For a cluster with Slurm: run this on the login node, it asks for the GPUs.
#   bash slurm.sh gpu                 can a job use a GPU? (seconds)
#   bash slurm.sh test                real training steps on one GPU, estimates the hours (about 20 min)
#   bash slurm.sh start [GPUs] [phase]   default: 4 GPUs, everything. Phases: see start.sh
#   bash slurm.sh status | stop
# Extra Slurm options (account, partition): SLURM_ARGS="-A myaccount" bash slurm.sh start 4
# Jobs are limited to TIME (default 12 h). start queues several; they run one after another and continue from the last epoch.
cd "$(dirname "$0")"
TIME="${TIME:-12:00:00}"; PART="${PART:-gpu}"; NAME=bitssl
case "${1:-}" in
  gpu)  exec srun -p "$PART" $SLURM_ARGS --gres=gpu:1 --cpus-per-task=2 --mem=8G --time=00:05:00 python3 gpu_test.py ;;
  test) . ./env.sh; exec srun -p "$PART" $SLURM_ARGS -J bitssl-test --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=01:00:00 bash check.sh --bench ;;
  start)
    . ./env.sh
    N="${2:-4}"; PHASE="${3:-all}"; JOBS="${JOBS:-$([ "$N" -ge 3 ] && echo 2 || echo 4)}"
    [ -f bundle/data/train_x80.npy ] && [ -f bundle/init/v3-ternary-alone/ckpt.pt ] || { echo "bundle/ is incomplete. Run: bash fetch.sh"; exit 1; }
    if [ -n "$(squeue -h -u "$USER" -n $NAME)" ]; then echo "Already queued or running:"; squeue -u "$USER" -n $NAME; exit 1; fi
    mkdir -p runs
    for i in $(seq "$JOBS"); do   # singleton: only one job of this name runs at a time
      sbatch -p "$PART" $SLURM_ARGS -J $NAME --dependency=singleton --nodes=1 --ntasks=1 --gres=gpu:"$N" --cpus-per-task=$((N * 16)) \
        --mem=$((N * 64))G --time="$TIME" --output="$PWD/runs/slurm-%j.log" --chdir="$PWD" \
        --export=ALL,PHASE="$PHASE" slurm_job.sh || exit 1
    done
    echo; squeue -u "$USER" -n $NAME; echo; echo "Watch it: python3 dash.py" ;;
  status) squeue -u "$USER" -n $NAME -o "%.10i %.9P %.8T %.10M %.10l %.6D %R" ;;
  stop)   scancel -u "$USER" -n $NAME; echo "Stopped. Continue with: bash slurm.sh start" ;;
  *) sed -n '2,8p' "$0" ;;
esac
