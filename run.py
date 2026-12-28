"""Runs the whole queue on every GPU PyTorch can see, one training job per GPU. Started by slurm_job.sh.

The experiments, their names and what they are: experiments.json. Training saves every epoch, so a killed or timed-out job continues
where it stopped, and a finished experiment is never trained again. Doesn't use nvidia-smi.
In the flags of experiments.json, TEACHER is the finished dinov3-fp-alone and @NAME:EPOCH the checkpoint another experiment keeps at that
epoch: the run waits for it, and is given up if that experiment is.
    python run.py NAME+NAME...          train these (names of experiments or groups)
    python run.py --plan [NAME ...]     only say what would run
"""
import fcntl, json, os, shutil, subprocess, sys, threading, time, urllib.error, urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC, RUNS, INIT = f"{ROOT}/src", f"{ROOT}/runs", f"{ROOT}/bundle/init"
EXP = json.load(open(f"{ROOT}/experiments.json"))
NAME = {e["folder"]: e["name"] for e in EXP}   # folders in runs/ keep their first names, so nothing finished is ever trained again
JOBS = {e["folder"]: e for e in EXP}
FOLDER = {e["name"]: e["folder"] for e in EXP}
SOURCE = {e["folder"]: [(FOLDER[n], int(ep)) for x in e["flags"].split() if x[0] == "@" for n, ep in [x[1:].split(":")]] for e in EXP}   # what it waits for
assert all(ep in JOBS[g]["stops"] for s in SOURCE.values() for g, ep in s), "an experiment waits for a checkpoint that is never kept"
HF_RUNS = "aarush22/bitssl-cluster-runs"


def chosen(names):
    """The folders of these experiments and groups."""
    old = dict(new=["dinov3-two-step", "contrastive-ours-both"])   # a word from before the names
    names = [n for x in names for n in old.get(x, [x])]
    return list(dict.fromkeys(e["folder"] for n in names for e in EXP if n in ("all", e["name"], e.get("group"))))


def tasks_for(names):
    """[(folder, stop)] of these experiments. First what other runs wait for, then the one with the most epochs left (with the runs that wait
    for it), so equally long experiments all go to their first stop, then to their second..."""
    jobs = [f for f in chosen(names) if "finished" not in JOBS[f]]
    first = {f: epoch_done(f"{RUNS}/{f}") or epoch_done(f"{INIT}/{f}") or (SOURCE[f][0][1] if "--branch" in JOBS[f]["flags"] else 0) for f in jobs}

    def order(f, stop):
        """(does nothing wait for this step?, minus the epochs from its start to the end of the longest chain)"""
        at = max([first[f]] + [s for s in JOBS[f]["stops"] if s < stop])
        after = [at - ep + order(g, JOBS[g]["stops"][0])[1] for g in jobs for h, ep in SOURCE[g] if h == f and ep >= stop]
        return not after, min([at - JOBS[f]["stops"][-1], *after])
    return sorted([(f, s) for f in jobs for s in JOBS[f]["stops"]], key=lambda t: order(*t))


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
        json.dump(dict(kw, desc=JOBS[job]["about"], t=time.time(), host=os.uname().nodename), f)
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


def path(x):
    """A flag's value, with TEACHER and @NAME:EPOCH as files."""
    if x[0] == "@":
        name, ep = x[1:].split(":")
        return f"{RUNS}/{FOLDER[name]}/ckpt_ep{ep}.pt"
    return f"{ROOT}/bundle/teacher_v3_fp.pt" if x == "TEACHER" else x


def do(job, stop, gpu, gib):
    """One job up to epoch stop: train, keep a copy of the checkpoint, score it. True if it worked."""
    d, script = f"{RUNS}/{job}", JOBS[job].get("script", "dino_train.py")
    if not os.path.exists(f"{d}/ckpt.pt") and os.path.isdir(f"{INIT}/{job}"):   # continued runs: checkpoint last, so a cut copy is redone
        for f in ("args.json", "log.jsonl", "ckpt.pt"):
            shutil.copy(f"{INIT}/{job}/{f}", f"{d}/{f}.part")
            os.replace(f"{d}/{f}.part", f"{d}/{f}")
    keep, log = f"{d}/ckpt_ep{stop}.pt", f"{d}/train.log"
    if not os.path.exists(keep):
        flags = [path(x) for x in JOBS[job]["flags"].split()]
        if script == "dino_train.py" and "--low_mem" not in flags and (gib < 60 or os.path.exists(f"{d}/low_mem")):
            flags += ["--low_mem", "1"]
        state(job, status="training", stop=stop, gpu=gpu)
        if not (epoch_done(d) >= stop and os.path.exists(f"{d}/DONE")):   # DONE is written after the last checkpoint is saved
            if os.path.exists(f"{d}/DONE"):
                os.remove(f"{d}/DONE")
            rc = sh([sys.executable, script, "--arm", d, *flags, "--skip0", "1", "--stop_ep", str(stop), "--desc", JOBS[job]["about"]], log, gpu)
            if rc:
                if script == "dino_train.py" and "out of memory" in tail(log).lower():
                    open(f"{d}/low_mem", "w").close()
                    say(f"{NAME[job]}: out of GPU memory, using the low-memory mode from now on")
                return False
            if epoch_done(d) < stop:   # LeJEPA ends early when the model has collapsed
                say(f"{NAME[job]}: training ended at epoch {epoch_done(d)}, before epoch {stop}")
                return False
        shutil.copy(f"{d}/ckpt.pt", keep + ".part")
        os.replace(keep + ".part", keep)
    state(job, status="scoring", stop=stop, gpu=gpu)
    return sh([sys.executable, "probe.py", "--arm", f"{d}/probe_ep{stop}", "--run", d, "--ckpt", keep, "--gpu", "1"], log, gpu) == 0 and done(job, stop)


def missing(job):
    """[(folder, epoch)] of the checkpoints it needs that aren't here. A branched run needs its source only until it has its own."""
    if "--branch" in JOBS[job]["flags"] and os.path.exists(f"{RUNS}/{job}/ckpt.pt"):
        return []
    return [(g, ep) for g, ep in SOURCE[job] if not os.path.exists(f"{RUNS}/{g}/ckpt_ep{ep}.pt")]


told = set()


def waits(job, stop, tasks):
    """True while it can't start because of another experiment. Gives it up if that one gave up or won't be trained."""
    for g, ep in missing(job):
        lost = g in given_up or done(g, ep) or (g, ep) not in tasks
        if lost or job not in told:
            say(f"{NAME[job]} " + (f"given up: there is no epoch-{ep} checkpoint of {NAME[g]}" if lost else f"waits for {NAME[g]} to reach epoch {ep}"))
            os.makedirs(f"{RUNS}/{job}", exist_ok=True)
            state(job, status="failed" if lost else "waiting", stop=stop)
            told.add(job)
        if lost:
            given_up.add(job)
        return True
    return False


def take(tasks):
    """The first task that can run now, with its lock held; None if there is none."""
    with mutex:
        for job, stop in tasks:
            if job in running or job in given_up or done(job, stop) or any(not done(j, s) for j, s in tasks if j == job and s < stop) or waits(job, stop, tasks):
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
        say(f"GPU {gpu}: {NAME[job]} -> epoch {stop}")
        try:
            ok = do(job, stop, gpu, gib)
        except Exception as e:   # a full disk, a missing file: count it, keep the other GPUs going
            ok = False
            say(f"{NAME[job]}: {type(e).__name__}: {e}")
        with mutex:
            if ok:
                say(f"GPU {gpu}: {NAME[job]} finished epoch {stop}")
                state(job, status="waiting" if any(j == job and not done(j, s) for j, s in tasks) else "finished", stop=stop)
            else:
                fails[job] = fails.get(job, 0) + 1
                say(f"{NAME[job]} FAILED ({fails[job]} of {MAX_FAILS}), see: bash slurm.sh log {NAME[job]}")
                if fails[job] >= MAX_FAILS:
                    given_up.add(job)
                state(job, status="failed" if job in given_up else "retrying", stop=stop)
            running.discard(job)
        lock.close()


def on_hf(folder):
    """Files of an experiment on Hugging Face; [] if none, None if it can't be checked."""
    try:
        repo = json.load(open(f"{RUNS}/.hf/config.json"))["repo"]
    except (OSError, ValueError, KeyError):
        repo = HF_RUNS
    try:
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main/{folder}", timeout=15) as r:
            return [os.path.basename(f["path"]) for f in json.load(r)]
    except urllib.error.HTTPError as e:
        return [] if e.code == 404 else None
    except (OSError, ValueError):
        return None


def plan(names):
    """For slurm.sh start: checks the names, leaves out what is finished here or on Hugging Face, prints the rest for the job."""
    known, note = [e["name"] for e in EXP], lambda *a: print(*a, file=sys.stderr)
    groups = list(dict.fromkeys(e["group"] for e in EXP if "group" in e))
    wrong = [n for n in names if n not in known + groups + ["new", "all"]]
    if wrong:
        sys.exit(f"No experiment called {', '.join(wrong)}. The names:\n  " + "\n  ".join(known) + "\nGroups:\n  " + "\n  ".join(groups))
    go, unchecked = [], False
    for f in chosen(names or ["all"]):
        stops, ep, hf, saved = JOBS[f]["stops"], epoch_done(f"{RUNS}/{f}"), [], epoch_done(f"{INIT}/{f}")
        if "finished" in JOBS[f]:
            note(f"  SKIP   {NAME[f]:<26} already finished, its results are on Hugging Face: {JOBS[f]['finished']}")
            continue
        here = all(done(f, s) for s in stops)
        if not here and not ep:   # nothing on this machine: was it run somewhere else?
            hf = on_hf(f)
            unchecked |= hf is None
        if here or hf and f"probe_ep{stops[-1]}" in hf:
            note(f"  SKIP   {NAME[f]:<26} already finished" + ("" if here else ", its results are on Hugging Face"))
        elif hf and "ckpt.pt" in hf:   # a run that only waited or failed at once has left a state file there
            note(f"  SKIP   {NAME[f]:<26} already started on another machine: Hugging Face has part of it")
        else:
            after = "".join(f", after {NAME[g]} reaches epoch {e}" for g, e in missing(f))
            note(f"  RUN    {NAME[f]:<26} " + (f"continues from epoch {ep}" if ep else f"starts from the saved epoch-{saved} checkpoint" if saved else "starts") + f", to epoch {stops[-1]}{after}")
            go.append(f)
    if unchecked:
        note("  (couldn't reach Hugging Face, so only this folder was checked for finished runs)")
    for f in list(go):   # sources stand before the runs that wait for them in experiments.json, so one pass is enough
        for g, e in missing(f):
            if g in go and not done(g, e):
                continue
            t = (f"{NAME[f]} needs the epoch-{e} checkpoint of {NAME[g]}, and {NAME[g]} is neither finished here nor part of this start.\n"
                 f"Start both: bash slurm.sh start 1 {NAME[g]} {NAME[f]}\nOr, if you have that checkpoint, put it at runs/{g}/ckpt_ep{e}.pt")
            if names:
                sys.exit(t)
            note(f"  LATER  {t}")
            go.remove(f)
            break
    if not go:
        sys.exit("Nothing to run.")
    print("+".join(NAME[f] for f in go))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--plan"]:
        plan(sys.argv[2:])
        sys.exit()
    names = (sys.argv[1] if len(sys.argv) > 1 else "all").split("+")
    tasks, g = tasks_for(names), gpus()
    if not tasks:
        sys.exit(f"nothing to train: {names}")
    os.makedirs(RUNS, exist_ok=True)
    say(f"{', '.join(names)}, {len(g)} GPU(s): " + ", ".join(f"{i} = {n}, {m:.0f} GiB" for i, n, m in g))
    threading.Thread(target=heartbeat, daemon=True).start()
    threading.Thread(target=uploader, daemon=True).start()
    th = [threading.Thread(target=worker, args=(*x, tasks, fails)) for fails in [{}] for x in g]
    [t.start() for t in th]
    [t.join() for t in th]
    say("QUEUE DONE" if all(done(j, s) for j, s in tasks) else "QUEUE ENDED" + (f", gave up on: {', '.join(sorted(NAME[j] for j in given_up))}" if given_up else ""))
    uploader("all")
    sys.exit(bool(given_up))
