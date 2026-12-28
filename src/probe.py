"""k-NN (k = 10, 20) and linear probe of every forward in a checkpoint. Runs the training script's own setup up to its resume section.
Run from src/:  python probe.py --arm <output folder> --run <run folder> --gpu 1
Forwards: s full-precision student, sq student made ternary, t full-precision teacher, tq teacher made ternary (LeJEPA has no teacher)."""
import argparse, json, math, os, re, shutil, sys, tempfile, time

GPU = "--gpu" in sys.argv and sys.argv[sys.argv.index("--gpu") + 1] == "1"
if not GPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
import torch.nn.functional as F


p = argparse.ArgumentParser()
p.add_argument("--arm", required=True)
p.add_argument("--run", required=True)
p.add_argument("--ckpt", default="")
p.add_argument("--threads", type=int, default=16)
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
torch.set_num_threads(a.threads)
os.makedirs(a.arm, exist_ok=True)

cpu = (lambda s: s) if GPU else lambda s: s.replace('torch.autocast("cuda", torch.bfloat16)', 'torch.autocast("cpu", enabled=False)').replace('"cuda"', '"cpu"')
tmp = tempfile.mkdtemp(prefix="monprobe")
open(f"{tmp}/core.py", "w").write(cpu(open("core.py").read()))
sys.path.insert(0, tmp)

run_args = json.load(open(f"{a.run}/args.json"))
DINO = "method" not in run_args
script = "dino_train.py" if DINO else "train.py"
src = open(script).read()
known = set(re.findall(r'"--(\w+)"', src))
argv = [script, "--arm", f"{tmp}/x", "--compile", "0"]
for k, v in run_args.items():
    # the last four only name checkpoints to start from or copy; everything scored is in this run's own checkpoint
    if k in known and k not in ("arm", "desc", "compile", "tckpt", "init_tckpt", "init_from", "branch") and v not in (None, ""):
        argv += [f"--{k}", str(v)]
sys.argv = argv
ns = {"__name__": "__main__", "__file__": os.path.abspath(script)}
exec(compile(cpu(src.split("# ---------------- resume")[0]), script, "exec"), ns)

ck = torch.load(a.ckpt or f"{a.run}/ckpt.pt", map_location="cuda" if GPU else "cpu")
NAMES = ("s", "sq", "t", "tq") if ns["teacher"] is not None else ("s", "sq")
if ns["teacher"] is not None:
    ns["teacher"].load_state_dict(ck["teacher"])
ns["student" if DINO else "model"].load_state_dict(ck["student" if DINO else "model"])
TWIN = DINO and run_args.get("twin")
if TWIN:   # two networks: the ternary model is the separate ternary student and its EMA, not the full-precision net made ternary
    ns["student_t"].load_state_dict(ck["student_t"])
    ns["teacher_t"].load_state_dict(ck["teacher_t"])
Xtr, Ytr, Xva, Yva = ns["Xtr"], ns["Ytr"], ns["Xva"], ns["Yva"]


def forward(name):
    """(train, val) features by readout, the forward named: full precision without 8-bit activations, ternary with."""
    bits, a8 = ("t", True) if name.endswith("q") else ("fp", False)
    if DINO:
        m = ns["teacher"] if name[0] == "t" else ns["student"]
        if TWIN and name.endswith("q"):
            m = ns["teacher_t"] if name[0] == "t" else ns["student_t"]
        ns["set_bits"](m, bits, a8)
        return {"cls": ns["feats"](m, Xtr)}, {"cls": ns["feats"](m, Xva)}
    if name[0] == "t":
        ns["set_teacher"](bits)
        e = ns["teacher"]["enc"]
    else:
        e = ns["enc"]
        ns["set_bits"](e, bits, a8)
    return ns["feats"](e, Xtr), ns["feats"](e, Xva)


@torch.no_grad()
def hits(ftr, fva, k, T=0.07):
    ftr, fva = F.normalize(ftr, dim=1), F.normalize(fva, dim=1)
    out = []
    for i in range(0, fva.shape[0], 500):
        sim, idx = (fva[i : i + 500] @ ftr.T).topk(k, dim=1)
        votes = torch.zeros(sim.shape[0], 100, device=sim.device).scatter_add_(1, Ytr[idx], (sim / T).exp())
        out.append(votes.argmax(1) == Yva[i : i + 500])
    return torch.cat(out).float()


pool = "cls" if DINO else ns["M"].POOL
n = Yva.shape[0]
r, H = dict(epoch=ck["epoch"] + 1, n_val=n), {}
for i, name in enumerate(NAMES):
    print(f"STAGE {time.time():.0f} scoring, model {i + 1} of {len(NAMES)}", flush=True)
    ftr, fva = forward(name)
    H[name] = hits(ftr[pool], fva[pool], 20)
    r[f"knn_{name}"], r[f"knn10_{name}"] = 100 * H[name].mean().item(), 100 * hits(ftr[pool], fva[pool], 10).mean().item()
    r[f"se_{name}"] = 100 * math.sqrt(H[name].mean().item() * (1 - H[name].mean().item()) / n)
    if not DINO:
        r[f"knn_cls_{name}"] = 100 * hits(ftr["cls"], fva["cls"], 20).mean().item()
    torch.manual_seed(0)
    r[f"lin_{name}"] = ns["linear_probe"](ftr[pool], fva[pool]) if DINO else ns["linear_probe"](ftr[pool], fva[pool], Ytr, Yva)
    H[f"lin_{name}"] = ns["linear_probe"].hits.float()
    print(name, {k: round(v, 2) for k, v in r.items() if k.endswith(f"_{name}")}, flush=True)
for x, y in (("s", "sq"), ("s", "t"), ("t", "tq"), ("sq", "tq"), ("s", "tq")):
    if y not in NAMES:
        continue
    d = H[x] - H[y]   # paired standard error of a difference between two forwards on the same val images
    r[f"se_{x}-{y}"] = 100 * d.std().item() / math.sqrt(n)
    r[f"se_lin_{x}-{y}"] = 100 * (H[f"lin_{x}"] - H[f"lin_{y}"]).std().item() / math.sqrt(n)
torch.save(H, f"{a.arm}/hits.pt")
json.dump(r, open(f"{a.arm}/probe.tmp", "w"), indent=1)
os.replace(f"{a.arm}/probe.tmp", f"{a.arm}/probe.json")   # last: this file marks the probe as done
shutil.rmtree(tmp)
