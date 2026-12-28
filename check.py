"""Preflight inside a job; --bench also times real training steps. The GPU numbers come from PyTorch, never from nvidia-smi."""
import os, re, shutil, subprocess, sys, tempfile, time
from run import INIT as SAVED, JOBS, NAME, RUNS, SOURCE, chosen, epoch_done, path

ROOT = os.path.dirname(os.path.abspath(__file__))
bad = []


def ok(cond, msg, fix=""):
    print(("  ok    " if cond else "  FAIL  ") + msg + ("" if cond or not fix else "\n        -> " + fix), flush=True)
    if not cond:
        bad.append(msg)
    return cond


SIZES = {"train_x80.npy": 2432428928, "train_y.npy": 253506, "validation_x80.npy": 96000128, "validation_y.npy": 10128}
ok(all(os.path.exists(f"{ROOT}/data/{f}") and os.path.getsize(f"{ROOT}/data/{f}") == n for f, n in SIZES.items()), "training data",
   "bash slurm.sh setup")
free = shutil.disk_usage(ROOT).free / 1e9
GROUPS = ("dinov3-check", "lejepa-check")
do = os.environ.get("DO", "bench")   # what this job will train; the test counts both groups
todo = [f for f in chosen(GROUPS if do == "bench" else do.split("+")) if "finished" not in JOBS[f]]
INIT = ("e-ours-no-contrastive", "v3-ours", "v3-fp-alone", "v3-ternary-alone", "f-ours-both", "lejepa-fp-alone", "lejepa-ternary-alone")
lost = [j for j in INIT if j in todo and do != "bench" and not os.path.exists(f"{RUNS}/{j}/ckpt.pt") and not os.path.exists(f"{SAVED}/{j}/ckpt.pt")]
ok(not lost and os.path.exists(f"{ROOT}/bundle/teacher_v3_fp.pt"), "checkpoints to continue from" + (f", missing: {', '.join(lost)}" if lost else ""), "bash slurm.sh setup")
size = lambda f: 0.32 if "script" in JOBS[f] else 1.06 if "--recipe v3" in JOBS[f]["flags"] else 0.47   # GB of one checkpoint: LeJEPA, DINOv3, DINO
need = 8 + sum(size(f) * sum(not os.path.exists(f"{RUNS}/{f}/{c}.pt") for c in ["ckpt"] + [f"ckpt_ep{s}" for s in JOBS[f]["stops"]]) for f in todo)
ok(free > need, f"disk: {free:.0f} GB free, {need:.0f} needed: the newest checkpoint of every run, one kept at each stop, 8 spare for files being written")
import torch
print(f"        PyTorch {torch.__version__}, built for CUDA {torch.version.cuda}")
if ok(torch.cuda.is_available() and torch.cuda.device_count() > 0, "PyTorch sees a GPU",
      "the driver isn't working for PyTorch either. Check `cat /proc/driver/nvidia/version` and `ls /dev/nvidia*`; the driver must be 525 or newer. "
      "'Driver/library version mismatch' needs a reboot by an admin. In a container, start it with GPU access."):
    for i in range(torch.cuda.device_count()):
        d = torch.device("cuda", i)
        fr, tot = (x / 2**30 for x in torch.cuda.mem_get_info(i))
        need = 36 if tot < 60 else 48
        a = torch.randn(8192, 8192, device=d, dtype=torch.bfloat16)
        for k in range(12):   # the first two are warm-up
            if k == 2:
                torch.cuda.synchronize(i)
                t = time.time()
            a @ a
        torch.cuda.synchronize(i)
        tf = 10 * 2 * 8192**3 / (time.time() - t) / 1e12
        print(f"        GPU {i}: {torch.cuda.get_device_name(i)}, {tot:.0f} GiB, {fr:.0f} free, {tf:.0f} TFLOPS" + (", low-memory mode" if tot < 60 else ""))
        ok(fr > need, f"GPU {i}: free memory", f"about {need} GiB needed; another process is using this GPU")
        ok(tf > 60, f"GPU {i}: speed", "far below an A100 (about 200-300); another job may be running on it")
        del a
    torch.cuda.empty_cache()
if bad:
    sys.exit("\nNOT READY: " + "; ".join(bad))
print("\nREADY")

if "--bench" in sys.argv:
    low, tmp = torch.cuda.get_device_properties(0).total_memory / 2**30 < 60, tempfile.mkdtemp(prefix="bitssl_bench")
    kind = lambda f: (JOBS[f].get("script"), "--bits t" in JOBS[f]["flags"], "--tckpt" in JOBS[f]["flags"])   # what one step costs
    print("\nTiming 60 real training steps of each kind on GPU 0. Compiling takes most of the time.", flush=True)
    ms = {}
    for j in ("v3-fp-alone-200", "v3-no-copying", "v3-fp-copying", "v3-common-lowrate", "lejepa-fp-alone", "lejepa-no-copying", "lejepa-common-recipe"):
        # the finished lejepa-fp-alone doesn't exist yet: its saved epoch-30 checkpoint stands in
        fl = [f"{SAVED}/lejepa-fp-alone/ckpt.pt" if x[0] == "@" else path(x) for x in JOBS[j]["flags"].split()]
        script = JOBS[j].get("script", "dino_train.py")
        fl += ["--low_mem", "1"] if low and script == "dino_train.py" else []
        p = subprocess.run([sys.executable, script, "--arm", f"{tmp}/{j}", *fl, "--skip0", "1", "--max_steps", "60"], cwd=f"{ROOT}/src",
                           capture_output=True, text=True)
        m = re.search(r"bench: (\d+) ms/step.*peak ([\d.]+) GiB", p.stdout)
        if not m:
            sys.exit(f"{NAME[j]} FAILED:\n{(p.stdout + p.stderr)[-3000:]}")
        ms[kind(j)] = int(m[1])
        print(f"  {NAME[j]:<26}{ms[kind(j)]:>5} ms/step{ms[kind(j)] * 247 / 1000:>7.0f} s/epoch   peak {m[2]} GiB", flush=True)
    shutil.rmtree(tmp)
    print("\nTEST PASSED. Next: bash slurm.sh start 4 " + " ".join(GROUPS))

    def hours(f, end):
        """From where it is now to epoch end. 1.08: measuring, scoring and compiling, from the finished DINOv3 runs (132 s/epoch in all, 122 of them steps)."""
        at = epoch_done(f"{RUNS}/{f}") or epoch_done(f"{SAVED}/{f}") or (SOURCE[f][0][1] if "--branch" in JOBS[f]["flags"] else 0)
        return ms[kind(f)] * 247 * max(0, end - at) / 3.6e6 * 1.08
    chain = lambda f, end: max([chain(g, ep) for g, ep in SOURCE[f]], default=0) + hours(f, end)
    for g in GROUPS:
        last = {f: JOBS[f]["stops"][-1] for f in chosen([g])}
        print(f"{g}: about {sum(hours(*x) for x in last.items()):.0f} GPU-hours; at least {max(chain(*x) for x in last.items()):.0f} hours on any number of GPUs, because some runs wait for others")
