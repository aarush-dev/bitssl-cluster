"""Live dashboard in the terminal. Needs no GPU, no nvidia-smi and no packages (any python3 from 3.6).
    python3 dash.py           live, refreshes every 5 s; Ctrl+C closes only the dashboard, training goes on
    python3 dash.py --once    print once and exit
"""
import json, os, shutil, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = ROOT + "/runs"
JOBS = [("a-ours-cross", "Ours, across precisions"), ("b-ours-within", "Ours, within ternary"), ("c-fp-alone", "Full precision alone"),
        ("d-ternary-alone", "Ternary alone"), ("e-ours-no-contrastive", "Ours, no contrastive"),
        ("v3-ours", "DINOv3, ours"), ("v3-fp-alone", "DINOv3, full precision"), ("v3-ternary-alone", "DINOv3, ternary alone"),
        ("v3-two-step", "DINOv3, two-step"), ("f-ours-both", "Ours, both contrastive")]
COLOR = {"training": 32, "scoring": 36, "finished": 34, "waiting": 33, "retrying": 33, "failed": 31, "queued": 90, "stopped?": 31}
TTY = sys.stdout.isatty()


def c(s, code):
    return "\033[%dm%s\033[0m" % (code, s) if TTY else s


def load(p):
    try:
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


def queue_alive():
    """The machine the queue runs on, or None: run.py writes the time every 15 s."""
    a = load(RUNS + "/alive.json")
    return a["host"] if a and time.time() - a["t"] < 120 else None


def scores(j, L):
    """{epoch: [student fp, student ternary, teacher fp, teacher ternary]}, k-NN from the log, k-NN / linear where it was scored."""
    show = (1, 0, 1, 0) if j.endswith("fp-alone") else (0, 1, 0, 1) if j.endswith("ternary-alone") else (0, 1, 1, 0) if j.endswith("two-step") else (1, 1, 1, 1)
    rows = {}
    for x in L:
        if "knn_s" in x:
            v = [x.get("knn_s"), x.get("knn_sq", x["knn_s"]), x.get("knn_t"), x.get("knn_tq", x.get("knn_t"))]
            rows[x["ep"] + 1] = ["%.1f" % a if s and a is not None else "-" for a, s in zip(v, show)]
    for e in (20, 50, 100):
        r = load("%s/%s/probe_ep%d/probe.json" % (RUNS, j, e))
        if r:
            rows[e] = ["%.1f / %.1f" % (r["knn_" + k], r["lin_" + k]) if s else "-" for k, s in zip(("s", "sq", "t", "tq"), show)]
    return rows


def frame():
    now, out, alive = time.time(), [], queue_alive()
    out.append(c(" BitDINO contrastive runs ", 7) + "  " + time.strftime("%d %b %H:%M:%S") + "   queue: " + (c("running on " + alive, 32) if alive else c("not running (waiting for GPUs? bash slurm.sh status)", 31)))
    out.append("")
    hf = load(RUNS + "/.hf/status.json")
    if hf:
        out[-1:] = [c("Hugging Face: last upload %s ago" % dur(now - hf["t"]), 32) if hf["ok"] else
                    c("Hugging Face: upload FAILED on %s, see runs/hf.log. No internet there? Run: bash slurm.sh upload auto" % hf["host"], 31), ""]
    table = []
    for j, name in JOBS:
        d = RUNS + "/" + j
        st, pr, L = load(d + "/state.json"), load(d + "/progress.json"), logs(d + "/log.jsonl")
        if not st:
            out.append("%-24s %s" % (name, c("queued", 90)))
            continue
        n, stop, s = (L[-1]["ep"] + 1 if L else 0), st["stop"], st["status"]
        if s in ("training", "scoring") and not alive:
            s = "stopped?"
        fresh = bool(pr) and s == "training" and pr["t"] > st["t"] and pr["ep"] >= n
        fr = pr["it"] / float(pr["ipe"]) if fresh else 0.0
        secs = sorted(x["sec"] for x in L[-5:])
        sec = secs[len(secs) // 2] if secs else None
        out.append("%-24s %s %s %3d/100   next stop %-3d  GPU %s" % (name, c("%-9s" % s, COLOR.get(s, 0)), bar((n + fr) / 100.0), n, stop, st.get("gpu", "-")))
        if s == "training":
            seen = max([st["t"]] + [pr["t"]] * bool(pr) + ([os.path.getmtime(d + "/train.log")] if os.path.exists(d + "/train.log") else []))
            if fresh:
                line = "step %d/%d" % (pr["it"], pr["ipe"])
                if sec:
                    line += "   %.0f s/epoch   %s to epoch %d   %s to 100" % (sec, dur((stop - n - fr) * sec), stop, dur((100 - n - fr) * sec))
            else:
                line = "loading and compiling, takes a few minutes"
            line += "   updated %s ago" % dur(now - seen)
            out.append(" " * 25 + line)
            if now - seen > 900:
                out.append(" " * 25 + c("no sign of life for 15 minutes: see runs/%s/train.log" % j, 31))
        if L and s != "finished":
            t = "loss %.3f %s" % (L[-1]["loss"], spark([x["loss"] for x in L]))
            X = [x["loss_x"] for x in L if "loss_x" in x]
            out.append(" " * 25 + t + ("   contrastive %.3f %s" % (X[-1], spark(X)) if X else ""))
        if s in ("failed", "retrying"):
            out.append(" " * 25 + c("see runs/%s/train.log" % j, 31))
        rows = scores(j, L)
        table += [(name if i == 0 else "", e, rows[e]) for i, e in enumerate(sorted(rows)[-3:])]
    out += ["", c("SCORES", 1) + "  k-NN / linear, last three per run; linear only at epochs 20, 50 and 100",
            "%-24s %-6s %-16s %-16s %-16s %s" % ("", "epoch", "student FP", "student ternary", "teacher FP", "teacher ternary")]
    out += ["%-24s %-6d %-16s %-16s %-16s %s" % ((a, e) + tuple(r)) for a, e, r in table] or ["none yet"]
    try:
        with open(RUNS + "/queue.log") as f:
            out += ["", c("QUEUE", 1)] + [l.rstrip() for l in f.readlines()[-5:]]
    except OSError:
        pass
    return out


if "--once" in sys.argv or not TTY:
    print("\n".join(frame()))
else:
    try:
        sys.stdout.write("\033[?1049h\033[?25l")
        while True:
            h = shutil.get_terminal_size().lines
            sys.stdout.write("\033[H" + "\n".join(l + "\033[K" for l in frame()[: h - 1]) + "\033[J")
            sys.stdout.flush()
            time.sleep(5)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\033[?1049l")
