"""Live dashboard in the terminal. Needs no GPU, no nvidia-smi and no packages (any python3 from 3.6).
    python3 dash.py           live; Ctrl+C closes only the dashboard, training goes on
    python3 dash.py --once    print once and exit
    python3 dash.py --list    every experiment: name, state, what it is

Is it running? Slurm is asked every 10 s. The machines' clocks can differ, so times written by the training machine are never compared with
this one's clock: what counts is that its heartbeat (runs/alive.json, every 15 s) keeps changing.
"""
import getpass, json, os, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = ROOT + "/runs"
with open(ROOT + "/experiments.json") as f:
    EXP = json.load(f)
COLOR = {"training": 32, "scoring": 36, "finished": 34, "waiting": 33, "retrying": 33, "failed": 31, "not started": 90, "stopped": 31, "checking": 90}
TTY = sys.stdout.isatty()
SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def c(s, code):
    return "\033[%dm%s\033[0m" % (code, s) if TTY else s


def load(p):
    try:
        os.listdir(os.path.dirname(p))   # a network disk shows other machines' new files sooner after this
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def logs(p):
    out = []
    try:
        with open(p) as f:
            for l in f:
                try:
                    out.append(json.loads(l))
                except ValueError:
                    pass
    except OSError:
        pass
    return [x for x in out if x.get("ep", -1) >= 0]


def stage(d):
    """(time, text) of the last thing a run said it is doing outside the training steps."""
    try:
        with open(d + "/train.log", "rb") as f:
            f.seek(max(0, os.path.getsize(d + "/train.log") - 20000))
            for l in reversed(f.read().decode(errors="replace").splitlines()):
                if l.startswith("STAGE "):
                    _, t, msg = l.split(" ", 2)
                    return float(t), msg
    except (OSError, ValueError):
        pass
    return 0.0, ""


def waiting_for(x):
    """[(name, epoch, epochs done)] of the checkpoints this experiment still needs from others: @NAME:EPOCH in its flags."""
    if "--branch" in x["flags"] and os.path.exists("%s/%s/ckpt.pt" % (RUNS, x["folder"])):   # it has gone on from there already
        return []
    out = []
    for a in x["flags"].split():
        if a[0] == "@":
            name, ep = a[1:].split(":")
            d = "%s/%s" % (RUNS, next(e["folder"] for e in EXP if e["name"] == name))
            if not os.path.exists("%s/ckpt_ep%s.pt" % (d, ep)):
                L = logs(d + "/log.jsonl")
                out.append((name, int(ep), L[-1]["ep"] + 1 if L else 0))
    return out


def epochs(x, L):
    """Epochs behind a run: its log, or where it branched off before its first own epoch is saved."""
    f = x["flags"].split()
    start = int(f[f.index("--branch") + 1].split(":")[1]) if "--branch" in f and not waiting_for(x) else 0
    return L[-1]["ep"] + 1 if L else start


def dur(s):
    s = int(max(0, s))
    return "%dh %02dm" % (s // 3600, s % 3600 // 60) if s >= 3600 else "%dm %02ds" % (s // 60, s % 60)


def bar(x, n=24):
    k = int(round(max(0.0, min(1.0, x)) * n))
    return "█" * k + "░" * (n - k)


def spark(v, n=24):
    v = v[-n:]
    if len(v) < 2:
        return ""
    lo, hi = min(v), max(v)
    return "".join("▁▂▃▄▅▆▇█"[int(7 * (x - lo) / (hi - lo + 1e-9))] for x in v)


class Queue:
    """What Slurm and the heartbeat say, polled."""

    def __init__(self):
        self.start, self.asked, self.jobs, self.beat, self.beat_at, self.offset = time.time(), 0, None, None, None, 0.0

    def poll(self):
        now = time.time()
        if now - self.asked >= 10:
            self.asked = now
            try:
                p = subprocess.run(["squeue", "-h", "-u", getpass.getuser(), "-n", "bitssl,bitssl2", "-o", "%T|%M|%R"], stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, timeout=8)
                self.jobs = [l.split("|") for l in p.stdout.decode().splitlines() if l.count("|") >= 2] if p.returncode == 0 else self.jobs
            except (OSError, subprocess.SubprocessError):   # no Slurm here, or it is slow: keep the last answer
                pass
        a = load(RUNS + "/alive.json")
        if a and a["t"] != self.beat:
            if self.beat is not None or abs(now - a["t"]) < 60:
                self.beat_at, self.offset = now, now - a["t"]   # this machine's clock minus the training machine's
            self.beat = a["t"]

    def state(self):
        """(running: True, False or None = not known yet, text)"""
        self.poll()
        now, jobs = time.time(), self.jobs or []
        up = [j for j in jobs if j[0] in ("RUNNING", "COMPLETING")]
        fresh = self.beat_at is not None and now - self.beat_at < 90
        if up:
            quiet = now - (self.beat_at or self.start)
            t = "running on %s for %s" % (up[0][2], up[0][1])
            return True, c(t, 32) + ("" if fresh else c("   starting: checking the GPUs, about a minute", 33) if quiet < 180 else
                                     c("   but silent for %s: bash slurm.sh log" % dur(quiet), 31))
        if fresh:
            return True, c("running", 32)
        if jobs:
            return False, c("waiting for GPUs, Slurm says %s" % jobs[0][2], 33)
        if self.jobs is None and now - self.start < 60:
            return None, c("checking, takes up to a minute", 90)
        return False, c("no job running", 90)


Q = Queue()


def scores(x, L):
    """{epoch: [student fp, student ternary, teacher fp, teacher ternary]}, k-NN from the log, k-NN / linear where it was scored."""
    j, f = x["folder"], x["flags"]
    fp, both = "--bits fp" in f, "--tround" in f
    show = [fp or both, not fp or both, fp or both or "--tckpt" in f, (not fp or both) and "--tckpt" not in f]   # a copied model is full precision
    if "lejepa" in f:   # no teacher
        show[2:] = False, False
    rows = {}
    for l in L:
        if "knn_s" in l:
            v = [l.get("knn_s"), l.get("knn_sq", l["knn_s"]), l.get("knn_t"), l.get("knn_tq", l.get("knn_t"))]
            rows[l["ep"] + 1] = ["%.1f" % a if s and a is not None else "-" for a, s in zip(v, show)]
    for e in sorted({20, 50, 100}.union(x["stops"])):
        r = load("%s/%s/probe_ep%d/probe.json" % (RUNS, j, e))
        if r:
            rows[e] = ["%.1f / %.1f" % (r["knn_" + k], r["lin_" + k]) if s else "-" for k, s in zip(("s", "sq", "t", "tq"), show)]
    return rows


def frame(tick=0):
    out, table, active, rest = [], [], [], []
    alive, text = Q.state()
    now = time.time() - Q.offset   # the training machine's clock
    spin = SPIN[tick % len(SPIN)] if alive and TTY else " "
    out.append(c(" BitDINO experiments ", 7) + "  " + time.strftime("%d %b %H:%M:%S") + "  " + spin + " " + text)
    hf = load(RUNS + "/.hf/status.json")
    if hf:
        out.append(c("Hugging Face: last upload %s ago" % dur(now - hf["t"]), 32) if hf["ok"] else
                   c("Hugging Face: the last upload failed (%s); it is retried every minute. See runs/hf.log" % hf["host"], 31))
    out.append("")
    for x in EXP:
        j, name, last = x["folder"], x["name"], x["stops"][-1]
        d = RUNS + "/" + j
        st, pr, L = load(d + "/state.json"), load(d + "/progress.json"), logs(d + "/log.jsonl")
        need = ", ".join("%s at epoch %d (now %d)" % w for w in waiting_for(x))
        if "finished" in x and not st:
            rest.append("%-26s %s  on Hugging Face: %s" % (name, c("%-9s" % "finished", COLOR["finished"]), x["finished"]))
            continue
        if not st:
            rest.append("%-26s %s" % (name, c("not started" + ("   needs " + need if need else ""), 90)))
            continue
        n, stop, s = epochs(x, L), st["stop"], st["status"]
        if s in ("training", "scoring") and not alive:
            s = "checking" if alive is None else "waiting" if Q.jobs else "stopped"
        rows = scores(x, L)
        if s == "finished":
            rest.append("%-26s %s  %d/%d" % (name, c("%-9s" % s, COLOR[s]), n, last))
        else:
            (at, msg), secs = stage(d), sorted(l["sec"] for l in L[-5:])
            sec = secs[len(secs) // 2] if secs else None
            step = bool(pr) and s == "training" and pr["t"] >= max(at, st["t"])   # the training steps are the newest sign of life
            fresh = step and pr["ep"] >= n
            fr = pr["it"] / float(pr["ipe"]) if fresh else 0.0
            active.append("%-26s %s %s %3d/%d   GPU %s" % (name, c("%-9s" % s, COLOR.get(s, 0)), bar((n + fr) / last), n, last, st.get("gpu", "-")))
            if s in ("training", "scoring"):
                if step and not fresh:
                    line, seen = "epoch %d done and saved" % n, pr["t"]
                elif fresh:
                    line, seen = "epoch %d, step %d of %d" % (n + 1, pr["it"], pr["ipe"]), pr["t"]
                    if sec:
                        line += "   %.0f s/epoch   %s to epoch %d   %s to %d" % (sec, dur((stop - n - fr) * sec), stop, dur((last - n - fr) * sec), last)
                    line += "   updated %s ago" % dur(now - seen)
                else:
                    seen = max(at, st["t"])
                    line = "%s   %s so far" % (msg if at >= st["t"] else "starting", dur(now - seen))
                active.append(" " * 27 + line)
                if now - seen > 900:
                    active.append(" " * 27 + c("nothing new for 15 minutes: bash slurm.sh log %s" % name, 31))
            if need and s in ("waiting", "failed"):
                active.append(" " * 27 + (c("starts when it has %s" % need, 33) if s == "waiting" else c("given up: it needs %s" % need, 31)))
            elif s == "waiting" and not alive:
                active.append(" " * 27 + c("saved up to epoch %d; goes on by itself when Slurm gives the GPUs" % n, 33))
            if s == "stopped":
                active.append(" " * 27 + c("saved up to epoch %d; continue with: bash slurm.sh start 1 %s" % (n, name), 33))
            if L:
                t = "loss %.3f %s" % (L[-1]["loss"], spark([l["loss"] for l in L]))
                X = [l["loss_x"] for l in L if "loss_x" in l]
                active.append(" " * 27 + t + ("   contrastive %.3f %s" % (X[-1], spark(X)) if X else ""))
            if s in ("failed", "retrying") and not need:
                active.append(" " * 27 + c("why: bash slurm.sh log %s" % name, 31))
        show = sorted(rows)[-1:] if s == "finished" else sorted(rows)[-3:]
        table += [(name if i == 0 else "", e, rows[e]) for i, e in enumerate(show)]
    out += active + [""] * bool(active) + rest
    out += ["", c("SCORES", 1) + "  k-NN / linear (linear only where a checkpoint is kept: epochs 20, 50, 100, 200)",
            "%-26s %-6s %-16s %-16s %-16s %s" % ("", "epoch", "student FP", "student ternary", "teacher FP", "teacher ternary")]
    out += ["%-26s %-6d %-16s %-16s %-16s %s" % ((a, e) + tuple(r)) for a, e, r in table] or ["none yet"]
    try:
        with open(RUNS + "/queue.log") as f:
            out += ["", c("QUEUE", 1)] + [l.rstrip() for l in f.readlines()[-5:]]
    except OSError:
        pass
    return out


if "--list" in sys.argv:
    for x in EXP:
        n = epochs(x, logs("%s/%s/log.jsonl" % (RUNS, x["folder"])))
        n = n if os.path.exists("%s/%s/ckpt.pt" % (RUNS, x["folder"])) else 0
        fin = "finished" in x or all(os.path.exists("%s/%s/probe_ep%d/probe.json" % (RUNS, x["folder"], e)) for e in x["stops"])
        print("%-26s %-13s %s" % (x["name"], "finished" if fin else "epoch %d" % n if n else "not started", x["about"] + ("   [%s]" % x["group"] if "group" in x else "")))
elif "--once" in sys.argv or not TTY:
    print("\n".join(frame()))
else:
    tick = 0
    try:
        sys.stdout.write("\033[?1049h\033[?25l")
        while True:
            h = shutil.get_terminal_size().lines
            sys.stdout.write("\033[H" + "\n".join(l + "\033[K" for l in frame(tick)[: h - 1]) + "\033[J")
            sys.stdout.flush()
            tick += 1
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\033[?1049l")
