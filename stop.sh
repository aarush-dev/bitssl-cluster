#!/bin/bash
# Stops training. At most one epoch is lost; bash start.sh continues.
cd "$(dirname "$0")"
P="$(cat runs/run.pid 2>/dev/null)"
[ -n "$P" ] && kill -0 "$P" 2>/dev/null || { echo "Not running."; exit 0; }
kill -TERM -- "-$P"
for i in $(seq 20); do kill -0 "$P" 2>/dev/null || break; sleep 1; done
kill -KILL -- "-$P" 2>/dev/null
rm -f runs/run.pid; echo "Stopped. Continue with: bash start.sh"
