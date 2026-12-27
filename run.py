"""Runs the whole queue on every GPU PyTorch can see, one training job per GPU. Started by slurm_job.sh.

Order: the four contrastive runs to epoch 20 (the check), then the DINOv3 runs and the no-contrastive run to 100, then the contrastive
runs to 100. Training saves every epoch, so a killed or timed-out job continues where it stopped. Doesn't use nvidia-smi.
    python run.py [contrastive20 | contrastive | dinov3 | new | all]
"""
import fcntl, json, os, shutil, subprocess, sys, threading, time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC, RUNS, INIT = f"{ROOT}/src", f"{ROOT}/runs", f"{ROOT}/bundle/init"
OURS = "--bits fp --tround t --dual 0.5 --own_teacher 1"
JOBS = {  # name: (flags, what it is)
    "a-ours-cross": (f"{OURS} --xnce 0.5 --xkey fp", "Ours: ternary student matched to the full-precision teacher"),
    "b-ours-within": (f"{OURS} --xnce 0.5 --xkey t", "Ours, not crossing: ternary student matched to the ternary teacher"),
    "c-fp-alone": ("--bits fp --xnce 0.5", "Full precision alone + ordinary contrastive loss"),
    "d-ternary-alone": ("--bits t --teacher LT --xnce 0.5", "Ternary alone + ordinary contrastive loss"),
    "e-ours-no-contrastive": (OURS, "Ours without the contrastive loss, continued from epoch 30"),
    "v3-ours": (f"--recipe v3 {OURS} --low_mem 1", "DINOv3, ours without rank-48, continued from epoch 20"),
    "v3-fp-alone": ("--recipe v3 --bits fp", "DINOv3, full precision alone, continued from epoch 20"),
    "v3-ternary-alone": ("--recipe v3 --bits t --teacher LT", "DINOv3, ternary alone, continued from epoch 20"),
    "v3-two-step": ("--recipe v3 --bits t --tckpt TEACHER", "DINOv3, ternary student distilled from the finished full-precision DINOv3"),
    "f-ours-both": (f"{OURS} --xnce 0.5 --xkey t --xnce_fp 1", "Ours, contrastive loss on both students, own-precision keys, continued from epoch 20"),
}
C, V = ["a-ours-cross", "c-fp-alone", "d-ternary-alone", "b-ours-within"], ["v3-ours", "v3-ternary-alone", "v3-fp-alone"]
E = "e-ours-no-contrastive"
CHECK = [(j, 20) for j in C]
FULL = [(j, s) for s in (50, 100) for j in C]
V3 = [(j, s) for s in (50, 100) for j in V]
NOX = [(E, 50), (E, 100)]
PHASES = {"contrastive20": CHECK, "contrastive": CHECK + FULL + NOX, "dinov3": V3, "all": CHECK + V3 + NOX + FULL}
NEW = [("v3-two-step", 20), ("f-ours-both", 50), ("v3-two-step", 50), ("v3-two-step", 100), ("f-ours-both", 100)]
PHASES["new"] = NEW
PHASES["all"] = PHASES["all"] + NEW
MAX_FAILS = 3
mutex, running, given_up = threading.Lock(), set(), set()


def say(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def gpus():
    """[(id for CUDA_VISIBLE_DEVICES, name, GiB)], asked in a child process so this one never holds GPU memory."""
    code = ("import torch, json; print('GPUS' + json.dumps([[torch.cuda.get_device_name(i), "
            "torch.cuda.get_device_properties(i).total_memory / 2**30] for i in range(torch.cuda.device_count())]))")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    out = [l for l in p.stdout.splitlines() if l.startswith("GPUS")]
    found = json.loads(out[0][4:]) if out else []
    if not found:
        sys.exit("PyTorch can't see a GPU. Run: bash slurm.sh gpu\n" + p.stderr[-1500:])
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = [x.strip() for x in vis.split(",")] if vis else [str(i) for i in range(len(found))]
    return [(i, n, m) for i, (n, m) in zip(ids, found)]


def done(job, stop):
    return os.path.exists(f"{RUNS}/{job}/probe_ep{stop}/probe.json")


def state(job, **kw):
    with open(f"{RUNS}/{job}/state.tmp", "w") as f:
        json.dump(dict(kw, desc=JOBS[job][1], t=time.time(), host=os.uname().nodename), f)
    os.replace(f"{RUNS}/{job}/state.tmp", f"{RUNS}/{job}/state.json")


def sh(cmd, log, gpu):
    env = {k: v for k, v in os.environ.items() if k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK")}   # a cluster may set these
    with open(log, "a") as f:
        f.write(f"\n+ {' '.join(cmd)}\n")
        f.flush()
        return subprocess.run(cmd, cwd=SRC, stdout=f, stderr=subprocess.STDOUT,
                              env=dict(env, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1")).returncode


def tail(path, n=4000):
    with open(path, "rb") as f:
        f.seek(max(0, os.path.getsize(path) - n))
        return f.read().decode(errors="replace")


def epoch_done(d):
    """Epochs finished, from the log line written just before each checkpoint."""
    try:
        return json.loads(open(f"{d}/log.jsonl").read().strip().split("\n")[-1])["ep"] + 1
    except (OSError, ValueError, IndexError):
        return 0


def do(job, stop, gpu, gib):
    """One job up to epoch stop: train, keep a copy of the checkpoint, score it. True if it worked."""
    d = f"{RUNS}/{job}"
    if not os.path.exists(f"{d}/ckpt.pt") and os.path.isdir(f"{INIT}/{job}"):   # continued runs: checkpoint last, so a cut copy is redone
        for f in ("args.json", "log.jsonl", "ckpt.pt"):
            shutil.copy(f"{INIT}/{job}/{f}", f"{d}/{f}.part")
            os.replace(f"{d}/{f}.part", f"{d}/{f}")
    keep, log = f"{d}/ckpt_ep{stop}.pt", f"{d}/train.log"
    if not os.path.exists(keep):
        flags = [f"{ROOT}/bundle/teacher_v3_fp.pt" if x == "TEACHER" else x for x in JOBS[job][0].split()]
        if "--low_mem" not in flags and (gib < 60 or os.path.exists(f"{d}/low_mem")):
            flags += ["--low_mem", "1"]
        state(job, status="training", stop=stop, gpu=gpu)
        if not (epoch_done(d) >= stop and os.path.exists(f"{d}/DONE")):   # DONE is written after the last checkpoint is saved
            if os.path.exists(f"{d}/DONE"):
                os.remove(f"{d}/DONE")
            rc = sh([sys.executable, "dino_train.py", "--arm", d, *flags, "--skip0", "1", "--stop_ep", str(stop), "--desc", JOBS[job][1]], log, gpu)
            if rc:
                if "out of memory" in tail(log).lower():
                    open(f"{d}/low_mem", "w").close()
                    say(f"{job}: out of GPU memory, using the low-memory mode from now on")
                return False
        shutil.copy(f"{d}/ckpt.pt", keep + ".part")
        os.replace(keep + ".part", keep)
    state(job, status="scoring", stop=stop, gpu=gpu)
    return sh([sys.executable, "probe.py", "--arm", f"{d}/probe_ep{stop}", "--run", d, "--ckpt", keep, "--gpu", "1"], log, gpu) == 0 and done(job, stop)


def take(tasks):
    """The first task that can run now, with its lock held; None if there is none."""
    with mutex:
        for job, stop in tasks:
            if job in running or job in given_up or done(job, stop) or any(not done(j, s) for j, s in tasks if j == job and s < stop):
                continue
            os.makedirs(f"{RUNS}/{job}", exist_ok=True)
            f = open(f"{RUNS}/{job}/lock", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:   # another run.py (a second allocation) has it
                f.close()
                continue
            except OSError:   # a file system without locks
                pass
            running.add(job)
            return job, stop, f
    return None


def heartbeat():
    """For dash.py, which may run on another machine (a login node)."""
    while True:
        with open(f"{RUNS}/alive.tmp", "w") as f:
            json.dump(dict(t=time.time(), host=os.uname().nodename), f)
        os.replace(f"{RUNS}/alive.tmp", f"{RUNS}/alive.json")
        time.sleep(15)


def uploader(mode="due"):
    """hf_upload.py in its own process, so a slow or failed upload never touches the training. "due" runs for as long as the queue does."""
    while os.path.exists(f"{RUNS}/.hf/config.json"):
        with open(f"{RUNS}/hf.log", "a") as f:
            subprocess.run([sys.executable, f"{ROOT}/hf_upload.py", mode], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        if mode != "due":
            return
        time.sleep(60)


def worker(gpu, name, gib, tasks, fails):
    while True:
        t = take(tasks)
        if t is None:
            if all(done(j, s) or j in given_up for j, s in tasks):
                return
            time.sleep(20)
            continue
        job, stop, lock = t
        say(f"GPU {gpu}: {job} -> epoch {stop}")
        try:
            ok = do(job, stop, gpu, gib)
        except Exception as e:   # a full disk, a missing file: count it, keep the other GPUs going
            ok = False
            say(f"{job}: {type(e).__name__}: {e}")
        with mutex:
            if ok:
                say(f"GPU {gpu}: {job} finished epoch {stop}")
                state(job, status="waiting" if any(j == job and not done(j, s) for j, s in tasks) else "finished", stop=stop)
            else:
                fails[job] = fails.get(job, 0) + 1
                say(f"{job} FAILED ({fails[job]} of {MAX_FAILS}), see runs/{job}/train.log")
                if fails[job] >= MAX_FAILS:
                    given_up.add(job)
                state(job, status="failed" if job in given_up else "retrying", stop=stop)
            running.discard(job)
        lock.close()


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    if phase not in PHASES:
        sys.exit(f"phase: {' | '.join(PHASES)}")
    tasks, g = PHASES[phase], gpus()
    os.makedirs(RUNS, exist_ok=True)
    say(f"phase {phase}, {len(g)} GPU(s): " + ", ".join(f"{i} = {n}, {m:.0f} GiB" for i, n, m in g))
    threading.Thread(target=heartbeat, daemon=True).start()
    threading.Thread(target=uploader, daemon=True).start()
    th = [threading.Thread(target=worker, args=(*x, tasks, fails)) for fails in [{}] for x in g]
    [t.start() for t in th]
    [t.join() for t in th]
    say("QUEUE DONE" if all(done(j, s) for j, s in tasks) else "QUEUE ENDED" + (f", gave up on: {', '.join(sorted(given_up))}" if given_up else ""))
    uploader("all")
    sys.exit(bool(given_up))
