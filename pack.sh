#!/bin/bash
# Packs scores and logs, without checkpoints, into one small file to take off the machine.
cd "$(dirname "$0")"
F="results_$(date +%Y%m%d_%H%M).tar.gz"
tar -czf "$F" --exclude='*.pt' --exclude='*.part' --exclude=lock runs && ls -lh "$F"
