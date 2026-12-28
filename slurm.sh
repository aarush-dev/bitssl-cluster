#!/bin/bash
# Everything goes through this script. Run it on the login node; it asks Slurm for the GPUs. You never call sbatch or srun yourself.
#   bash slurm.sh all [GPUs]          EVERYTHING in order: setup, gpu, test, start, watch. Stops at the first problem; run it again to
#                                     continue, finished steps are skipped. Default: 4 GPUs
#   bash slurm.sh setup               download and install (login node, needs internet, about 14 GB, safe to repeat)
#   bash slurm.sh gpu                 can a job use a GPU? (seconds)
#   bash slurm.sh test                job: real training steps on one GPU, estimates the hours (about 20 min)
#   bash slurm.sh overfit             job, one GPU: the small overfitting test, src/overfit.py (downloads its data first)
#   bash slurm.sh list                every experiment: its name, whether it is finished, what it is
#   bash slurm.sh start GPUs NAME...  train these experiments or groups, e.g.: bash slurm.sh start 4 dinov3-check lejepa-check
#                                     Finished ones are skipped, half-finished ones continue. No name: everything unfinished
#   bash slurm.sh watch               live dashboard, Ctrl+C closes only the dashboard
#   bash slurm.sh status              waiting or running?
#   bash slurm.sh log [NAME]          follow the newest log, or one experiment's training log
#   bash slurm.sh stop                stop; start again to continue from the last saved epoch
#   bash slurm.sh upload              put all scores, logs and checkpoints on Hugging Face. The first time it installs the hf command and
#                                     asks for your token; from then on training uploads by itself after every step
#   bash slurm.sh pack                scores and logs in one small file
# Extra Slurm options, e.g. an account:  SLURM_ARGS="-A myaccount" bash slurm.sh start 4
# A second training job next to the first: NAME=bitssl2 bash slurm.sh start 2 lejepa-check   (NAME=bitssl2 also for status and stop)
# Partition and time limit:              PART=gpu TIME=12:00:00 (the defaults)
cd "$(dirname "$0")"
TIME="${TIME:-12:00:00}"; PART="${PART:-gpu}"; NAME="${NAME:-bitssl}"
mkdir -p runs
submit() {  # job name, GPUs, time, log, what slurm_job.sh should do, more sbatch options
  local n=$1 g=$2 t=$3 log=$4 do=$5 c m x; shift 5
  c=$((g * 16)); m=$((g * 64))   # never more than the partition's biggest machine has (memory: 90% of it)
  x="$(sinfo -h -N -p "$PART" -o %c 2>/dev/null | sort -n | tail -1)"; [[ "$x" =~ ^[0-9]+$ ]] && [ "$x" -lt "$c" ] && c=$x
  x="$(sinfo -h -N -p "$PART" -o %m 2>/dev/null | sort -n | tail -1)"; [[ "$x" =~ ^[0-9]+$ ]] && [ $((x * 9 / 10240)) -lt "$m" ] && m=$((x * 9 / 10240))
  sbatch -p "$PART" $SLURM_ARGS -J "$n" --nodes=1 --ntasks=1 --gres=gpu:"$g" --cpus-per-task="$c" --mem="${m}G" \
    --time="$t" --output="$PWD/runs/$log" --chdir="$PWD" --export=ALL,DO="$do" "$@" "${SCRIPT:-slurm_job.sh}"
}
ready() {
  . ./env.sh
  [ -f bundle/data/train_x80.npy ] && [ -f bundle/teacher_v3_fp.pt ] && [ -f bundle/init/lejepa-ternary-alone/ckpt.pt ] || { echo "Downloads are incomplete. Run: bash slurm.sh setup"; exit 1; }
}
hf_setup() {  # the hf command and the login, once
  . ./env.sh
  "$PY" -c "import huggingface_hub" 2>/dev/null || { echo "Installing the Hugging Face command line tool"
    PIP_CONFIG_FILE=/dev/null "$PY" -m pip install -q --no-cache-dir --retries 10 huggingface_hub==2.8.0 || return 1; }
  [ -f runs/.hf/config.json ] && [ -z "$HF_REPO" ] || "$PY" hf_upload.py setup
}
uploads() {  # the jobs upload by themselves; this steps in from the login node when the GPU machine can't (no internet)
  export PY NAME
  nohup bash -c 'while [ -n "$(squeue -h -u "$USER" -n "$NAME,bitssl-overfit")" ]; do "$PY" hf_upload.py backup; sleep 60; done; "$PY" hf_upload.py all' >> runs/hf.log 2>&1 < /dev/null &
}
step() { echo; echo "=== [$1 of 5] $2   ($(date +%H:%M:%S))"; }
fail() { echo; echo "=== STOPPED at step $1. Fix it (or send the lines above), then run the same command again."; exit 1; }
case "${1:-}" in
  all)
    step 1 "Download and install (10-15 min the first time)"
    bash setup.sh || fail "1, setup"
    step 2 "Can a job use a GPU? (waits for a free one)"
    bash slurm.sh gpu || fail "2, GPU check"
    step 3 "Real training steps on one GPU (about 20 min, once it has a GPU)"
    if grep -q "TEST PASSED.*lejepa-check" runs/test.log 2>/dev/null; then echo "Passed before, skipped."; else
      . ./env.sh; : > runs/test.log
      tail -n +1 -f runs/test.log & T=$!
      trap 'kill $T 2>/dev/null' EXIT
      submit bitssl-test 1 01:00:00 test.log bench --wait; RC=$?
      sleep 3; kill $T; wait $T 2>/dev/null
      [ $RC = 0 ] && grep -q "TEST PASSED" runs/test.log || fail "3, test"
    fi
    step 4 "Start training on ${2:-4} GPU(s)"
    if [ -n "$(squeue -h -u "$USER" -n $NAME)" ]; then echo "Already queued or running."; else bash slurm.sh start "${2:-4}" || fail "4, start"; fi
    step 5 "Live dashboard. You can press Ctrl+C or log out now, training goes on. Come back with: bash slurm.sh watch"
    sleep 6; exec python3 dash.py ;;
  setup) exec bash setup.sh ;;
  gpu)   exec srun -p "$PART" $SLURM_ARGS -J bitssl-gpu --gres=gpu:1 --cpus-per-task=2 --mem=8G --time=00:05:00 python3 gpu_test.py ;;
  test)
    ready; : > runs/test.log
    submit bitssl-test 1 01:00:00 test.log bench || exit 1
    echo "Follow it: bash slurm.sh log    (Ctrl+C stops only the display)" ;;
  start)
    ready
    N="${2:-4}"; [[ "$N" =~ ^[0-9]+$ ]] || { echo "First the number of GPUs, then the names: bash slurm.sh start 4 dinov3-check"; exit 1; }
    JOBS="${JOBS:-$([ "$N" -ge 3 ] && echo 2 || echo 4)}"
    if [ -n "$(squeue -h -u "$USER" -n $NAME)" ]; then echo "Already queued or running:"; squeue -u "$USER" -n $NAME; exit 1; fi
    [ -f runs/.hf/config.json ] || { [ -t 0 ] && hf_setup; } || echo "Training WITHOUT uploads to Hugging Face. To turn them on: bash slurm.sh upload"
    PLAN="$("$PY" run.py --plan "${@:3}")" || exit 1
    K=$(awk -F+ '{print NF}' <<< "$PLAN")   # one experiment per GPU
    [ "$N" -le "$K" ] || { echo "Taking $K GPU(s), not $N: one experiment uses one GPU."; N=$K; }
    for i in $(seq "$JOBS"); do   # singleton: one at a time, each continues where the last one was cut off
      submit $NAME "$N" "$TIME" "slurm-%j.log" "$PLAN" --dependency=singleton || exit 1
    done
    [ ! -f runs/.hf/config.json ] || uploads
    echo; echo "$JOBS jobs queued; they run one after another past the time limit. Watch: bash slurm.sh watch" ;;
  overfit)
    . ./env.sh
    bash overfit_setup.sh || exit 1
    export PY
    T="$(squeue -h -u "$USER" -n $NAME -o %i | paste -sd: -)"   # queued or running training: the test starts after it
    SCRIPT='--wrap=cd src && exec "$PY" -u overfit.py' submit bitssl-overfit 1 "$TIME" overfit.log overfit ${T:+--dependency=afterany:$T} || exit 1
    echo "${T:+It starts by itself when the training has ended. }Follow it: tail -f runs/overfit.log" ;;
  watch)  exec python3 dash.py ;;
  status) squeue -u "$USER" -n $NAME,bitssl-test,bitssl-overfit -o "%.10i %.12j %.9P %.10T %.10M %.10l %R" ;;
  list)   exec python3 dash.py --list ;;
  log)    D="$(python3 -c 'import json,sys; print({e["name"]: e["folder"] for e in json.load(open("experiments.json"))}.get(sys.argv[1], sys.argv[1]))' "${2:-}")"
          F="${D:+runs/$D/train.log}"; F="${F:-$(ls -t runs/*.log 2>/dev/null | head -1)}"
          [ -f "$F" ] || { echo "No log yet."; exit 1; }; echo "== $F"; exec tail -n 40 -f "$F" ;;
  stop)   scancel -u "$USER" -n $NAME,bitssl-test,bitssl-overfit; echo "Stopped. Continue with: bash slurm.sh start" ;;
  upload)
    hf_setup || exit 1
    [ "${2:-}" = auto ] || exec "$PY" hf_upload.py all
    uploads; echo "Uploading in the background until the training jobs end. Log: runs/hf.log" ;;
  pack)   F="results_$(date +%Y%m%d_%H%M).tar.gz"; tar -czf "$F" --exclude='*.pt' --exclude='*.part' --exclude=lock --exclude=.hf runs && ls -lh "$F" ;;
  *) sed -n '2,21p' "$0" ;;
esac
