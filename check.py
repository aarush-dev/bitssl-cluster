"""Preflight inside a job; --bench also times real training steps. The GPU numbers come from PyTorch, never from nvidia-smi."""
import os, re, shutil, subprocess, sys, tempfile, time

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
INIT = ("e-ours-no-contrastive", "v3-ours", "v3-fp-alone", "v3-ternary-alone", "f-ours-both")
ok(all(os.path.exists(f"{ROOT}/bundle/init/{j}/ckpt.pt") for j in INIT) and os.path.exists(f"{ROOT}/bundle/teacher_v3_fp.pt"), "checkpoints to continue from", "same as above")
free = shutil.disk_usage(ROOT).free / 1e9
ok(free > 25, f"disk: {free:.0f} GB free, about 25 needed for checkpoints")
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
    from run import JOBS
    low, tmp = torch.cuda.get_device_properties(0).total_memory / 2**30 < 60, tempfile.mkdtemp(prefix="bitssl_bench")
    print("\nTiming 60 real training steps on GPU 0. Compiling takes most of the time.", flush=True)
    ms = {}
    for j in ("a-ours-cross", "b-ours-within", "c-fp-alone", "d-ternary-alone", "v3-ours", "v3-fp-alone"):
        fl = JOBS[j][0].split() + (["--low_mem", "1"] if low and "--low_mem" not in JOBS[j][0] else [])
        p = subprocess.run([sys.executable, "dino_train.py", "--arm", f"{tmp}/{j}", *fl, "--skip0", "1", "--max_steps", "60"], cwd=f"{ROOT}/src",
                           capture_output=True, text=True)
        m = re.search(r"bench: (\d+) ms/step.*peak ([\d.]+) GiB", p.stdout)
        if not m:
            sys.exit(f"{j} FAILED:\n{(p.stdout + p.stderr)[-3000:]}")
        ms[j] = int(m[1])
        print(f"  {j:<18}{ms[j]:>5} ms/step{ms[j] * 247 / 1000:>7.0f} s/epoch   peak {m[2]} GiB", flush=True)
    shutil.rmtree(tmp)
    h = lambda j, n: ms[j] * 247 * n / 3.6e6
    one = [h("a-ours-cross", 100), h("b-ours-within", 100), h("c-fp-alone", 100), h("d-ternary-alone", 100), h("a-ours-cross", 70),
           h("v3-ours", 80), h("v3-fp-alone", 80), h("v3-fp-alone", 80)]
    n = torch.cuda.device_count()
    print("\nTEST PASSED. Next: bash slurm.sh start 4")
    print(f"Everything: about {sum(one) * 1.08:.0f} hours on one GPU" + (f", {max(sum(one) / n, max(one)) * 1.12:.0f} on these {n}" if n > 1 else "") +
          f". The epoch-20 check: about {(h('a-ours-cross', 20) + h('b-ours-within', 20) + h('c-fp-alone', 20) + h('d-ternary-alone', 20)) * 1.15:.1f} on one GPU.")
