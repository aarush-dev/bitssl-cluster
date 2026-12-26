#!/bin/bash
# Starts (or continues) training in the background, on every GPU PyTorch can see. You can log out; it keeps running.
#   bash start.sh                 everything, contrastive runs to epoch 20 first
#   bash start.sh contrastive20   only the four contrastive runs, to epoch 20
#   bash start.sh contrastive     the contrastive runs and the no-contrastive run, to epoch 100
#   bash start.sh dinov3          only the DINOv3 runs, to epoch 100
#   CUDA_VISIBLE_DEVICES=0 bash start.sh    use only GPU 0
cd "$(dirname "$0")"; . ./env.sh
mkdir -p runs
if [ -f runs/run.pid ] && kill -0 "$(cat runs/run.pid)" 2>/dev/null; then echo "Already running (pid $(cat runs/run.pid)). Watch it: python3 dash.py"; exit 1; fi
"$PY" check.py || exit 1
setsid nohup "$PY" run.py "${1:-all}" >> runs/queue.log 2>&1 < /dev/null &
echo $! > runs/run.pid
sleep 8
if ! kill -0 "$(cat runs/run.pid)" 2>/dev/null; then echo "It stopped right away:"; tail -20 runs/queue.log; exit 1; fi
tail -4 runs/queue.log
echo; echo "Training has started. Watch it: python3 dash.py"
