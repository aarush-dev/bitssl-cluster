"""Is a gain on ImageNet-100 real, or is the model fitted to that one small dataset? Three checks on finished checkpoints, no training.
Run from src/, after overfit_setup.sh:  python overfit.py             every model below, then every runs/*/ckpt_ep*.pt (DINOv3 and LeJEPA)
                                        python overfit.py NAME...     only these;   --list = names, download addresses, checksums
Results: runs/overfit/<name>.json (a finished one is skipped), <name>.pt (right or wrong per image), table.txt. Uses the GPU if it sees one.

1. OTHER DATA. k-NN (20 neighbours, or the smallest class if smaller) and linear probe on frozen features of five datasets the models never
   saw, official train and test images, resized to 64 px:
     CIFAR-10      ordinary objects, 32 px originals: the closest to ImageNet
     CIFAR-100     the same kind of image, 100 finer classes
     EuroSAT       satellite images, 64 px originals: far from ImageNet
     Flowers-102   fine-grained flowers with only 10 training images per class; ImageNet-100 has no flower class
     GTSRB         traffic signs, small originals: shapes and symbols instead of natural objects
   (Not used: Oxford Pets, because ImageNet-100 has many of its dog breeds; Food-101, a 5 GB download.)
2. SEEN OR UNSEEN. k-NN on ImageNet-100 with all training images as the bank: 25,000 training images as queries (each left out of the bank)
   against the 5,000 validation images (each with one training image left out, so the banks are equally large), five training images of the
   same class for every validation image. Also without the queries that have a near-copy in the bank (correlation above 0.95 of 16 px
   thumbnails, mirrored or not). Raw pixels give the gap of a "model" that memorised nothing.
3. OWN LOSS. The self-supervised loss, from the trainer's own code, on validation images against training images of the same classes, with
   the same crops, masks and random numbers: 9 batches of 512, two draws (one without a GPU). DINOv3: the checkpoint's student against its own teacher.
   LeJEPA: its own loss, also for a run that copies a frozen model.

What would mean overfitting: a method that wins on ImageNet-100 validation but not on the other datasets (its gain is specific to ImageNet-100);
or a seen-unseen gap in k-NN that is clearly larger than the full-precision model's or raw pixels' and grows from epoch 50 to 100
WHILE validation accuracy stalls or falls. The loss gap can be compared only between runs with the same kind of teacher (frozen or own average),
because a teacher has seen the training images too; for LeJEPA between any runs.
What would not: a gap alone. Every trained model fits its training images a little better; a gap that grows while accuracy on unseen images and on
the other datasets also grows costs nothing. If the ranking of methods is the same on the other datasets, the gain is not specific to ImageNet-100.
None of this shows that the gain holds when TRAINING on another dataset; only training there can.

Errors, all one standard error: accuracy on 5,000 to 12,630 test images 0.4 to 0.7 points, seen-unseen gap about 0.8, loss gap from the spread of the
9 batches. Two models are compared on the same images (paired), which is tighter: about 0.6 points on ImageNet-100, 0.2 to 0.3 on the mean of the five
datasets. They cover the choice of test images, not the luck of a training run: each model was trained once."""
import glob, json, math, os, re, shutil, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS, OUT, EXTRA = f"{ROOT}/runs", f"{ROOT}/runs/overfit", f"{ROOT}/bundle/overfit"
HF1 = "https://huggingface.co/aarush22/bitssl-cluster-runs/resolve/b43793f1199c70cf4fd3451b4d902f2dab296379"
HF2 = "https://huggingface.co/aarush22/cvpr-aarush-2/resolve/197524962e0421a36f0cfe54dc94921ef48ab3e4/bitssl/dinov3"
SETS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "eurosat": "EuroSAT", "flowers": "Flowers", "gtsrb": "GTSRB"}
KNOWN = [  # plain name, epoch, folder in runs/, address, checkpoint file, sha256. Finished models first
    ("full precision alone", 100, "v3-fp-alone", HF1, "ckpt_ep100.pt", "5d914fbf1915fbaaa2f17c39bdb5d7df6b12dfbec6161008e4120b0dc619e5f2"),
    ("common recipe", 100, "common-recipe", HF2, "ckpt_ep100.pt", "28cec7c3764a1506e587ed09aea7a121e6b104e0143f5056400f73a0e8143f37"),
    ("switch from common recipe", 100, "common-handoff", HF2, "ckpt.pt", "9b2b1d93a64e1fe03063b009bc5219162ea58c9fba71318a52e8bcbb6d8f9531"),
    ("two-step", 100, "v3-two-step", HF1, "ckpt_ep100.pt", "29cc2ced7958abe792fb7a4ec891d4e9ab64df01206582c6671d18bf96aefb1f"),
    ("switch from two-step", 100, "teacher-handoff", HF2, "ckpt.pt", "941fc4846606705561055a85826337070972bec9e671b70762e099fe7357fe5b"),
    ("ternary alone", 100, "v3-ternary-alone", HF1, "ckpt_ep100.pt", "d71de0b14eb6895fa75de0e3009662e7113aed4925022d71169e6016a2a67ba2"),
    ("full precision own average", 90, "fp-own-average", HF2, "ckpt_ep90.pt", "53d39c195541c6cfbf1048798b11dbf4b8b05db71e198403ec306fde51dd9bda"),
    ("full precision alone", 50, "v3-fp-alone", HF1, "ckpt_ep50.pt", "61e60d7b39ef39f5930f34d2410c6bcdcc0f95371065847cfdd2867b35517c32"),
    ("common recipe", 50, "common-recipe", HF2, "ckpt_ep50.pt", "628859564609f21239348a73c4038f21a29b4cf1b9f42d8edfe92e22c3f1e78b"),
    ("two-step", 50, "v3-two-step", HF1, "ckpt_ep50.pt", "de477028c3b8e6d9ff5d506c125997bb463abf2392c0ad826c8ebb11d5256a36"),
    ("ternary alone", 50, "v3-ternary-alone", HF1, "ckpt_ep50.pt", "263258b538d9514d06310933eeb32a7772762b19a7af535a4aaea5d289b2fba4"),
    ("full precision own average", 50, "fp-own-average", HF2, "ckpt_ep50.pt", "ec64675c9899778d11b6e2166acd0ccb516b54f77447adbdf7aeab1c12219e2b"),
    ("full precision own average", 80, "fp-own-average", HF2, "ckpt_ep80.pt", "00fc7dece0ddf5091df6e484b9e83ef76e3e8ee93a4a7a8aaf8722022d68a49a"),
    ("common recipe", 20, "common-recipe", HF2, "ckpt_ep20.pt", "a61c2bdc999e9afaf68de5add586f889077b2dfeeb13c461d8ae6c698ea71bec"),
]
PAIRS = [  # which gain is being checked: this model minus that one, both finished
    ("switch from common recipe", "common recipe"), ("switch from two-step", "two-step"), ("switch from common recipe", "full precision alone"),
    ("common recipe", "two-step"), ("two-step", "full precision alone"), ("full precision own average", "full precision alone"),
    ("dinov3-switch-lowrate", "dinov3-common-lowrate"), ("dinov3-fp-switch", "dinov3-fp-copying"), ("dinov3-no-copying", "common recipe"),
    ("lejepa-switch", "lejepa-common-recipe"), ("lejepa-switch", "lejepa-fp-alone")]


def models():
    """name -> title, epoch, folder with args.json, checkpoint, address, sha256. A copy in runs/ is used before a downloaded one."""
    out, seen = {}, set()
    for title, ep, folder, url, file, sha in KNOWN:
        name, local = f"{folder}_ep{ep}", f"{RUNS}/{folder}/ckpt_ep{ep}.pt"
        d = os.path.dirname(local) if os.path.exists(local) else f"{EXTRA}/ckpt/{name}"
        out[name] = dict(title=title, epoch=ep, dir=d, ckpt=local if os.path.exists(local) else f"{d}/ckpt.pt", url=f"{url}/{folder}", file=file, sha=sha)
        seen.add(local)
    names = {e["folder"]: e["name"] for e in json.load(open(f"{ROOT}/experiments.json"))} | {k[2]: k[0] for k in KNOWN}
    for p in sorted(glob.glob(f"{RUNS}/*/ckpt_ep*.pt")):
        d, ep = os.path.dirname(p), int(re.search(r"ckpt_ep(\d+)\.pt$", p)[1])
        a = json.load(open(f"{d}/args.json")) if os.path.exists(f"{d}/args.json") else {}
        if p not in seen and (a.get("recipe") == "v3" or a.get("method") == "lejepa"):
            f = os.path.basename(d)
            out[f"{f}_ep{ep}"] = dict(title=names.get(f, f), epoch=ep, dir=d, ckpt=p, url="", file="", sha="")
    return out


def score(name, m):
    global torch, F
    import numpy as np
    import torch
    import torch.nn.functional as F
    t0, gpu = time.time(), torch.cuda.is_available()
    dev = "cuda" if gpu else "cpu"
    cpu = (lambda s: s) if gpu else lambda s: s.replace('torch.autocast("cuda", torch.bfloat16)', 'torch.autocast("cpu", enabled=False)').replace('"cuda"', '"cpu"')
    tmp = tempfile.mkdtemp(prefix="overfit")
    open(f"{tmp}/core.py", "w").write(cpu(open("core.py").read()))
    sys.path.insert(0, tmp)

    # the trainer's own setup, up to its resume section, as in probe.py
    a = json.load(open(f"{m['dir']}/args.json"))
    dino = "method" not in a
    script = "dino_train.py" if dino else "train.py"
    src = open(script).read()
    known = set(re.findall(r'"--(\w+)"', src))
    sys.argv = [script, "--arm", f"{tmp}/x", "--compile", "0"]
    for k, v in a.items():
        if k in known and k not in ("arm", "desc", "compile", "tckpt", "init_tckpt", "init_from", "branch") and v not in (None, ""):
            sys.argv += [f"--{k}", str(v)]
    ns = {"__name__": "__main__", "__file__": os.path.abspath(script)}
    exec(compile(cpu(src.split("# ---------------- resume")[0]), script, "exec"), ns)
    shutil.rmtree(tmp)
    Xtr, Ytr, Xva, Yva, set_bits = ns["Xtr"], ns["Ytr"], ns["Xva"], ns["Yva"], ns["set_bits"]

    ck = torch.load(m["ckpt"], map_location="cpu")
    assert ck["epoch"] + 1 == m["epoch"], f"checkpoint is from epoch {ck['epoch'] + 1}, not {m['epoch']}"
    tern = a["bits"] != "fp" or bool(a.get("own_teacher"))   # the one-run method is scored as its ternary model
    bits, frozen = ("t", True) if tern else ("fp", False), bool(a.get("tckpt"))
    if dino:
        student, teacher = ns["student"], ns["teacher"]
        student.load_state_dict(ck["student"])
        teacher.load_state_dict(ck["teacher"])
        set_bits(student, *bits)
        if frozen:   # the frozen full-precision model that was copied; its features are another row's, only the loss needs it
            set_bits(teacher, "fp", False)
        elif tern:
            set_bits(teacher, *bits)
        nets = {"student": student, "average": None if frozen else teacher}
        cls = lambda net, x: net.backbone(x)
        center = ns["center"]
    else:
        ns["model"].load_state_dict(ck["model"])
        set_bits(ns["enc"], *bits)
        nets = {"student": ns["enc"], "average": None}
        cls = lambda net, x: net(x)[:, 0]
        center = lambda x: ns["center"](x, 64)
    del ck
    autocast = (lambda: torch.autocast("cuda", torch.bfloat16)) if gpu else (lambda: torch.autocast("cpu", enabled=False))

    @torch.no_grad()
    def feats(net, X, prep):
        net.eval()
        out, n, t1 = [], 1024 if gpu else 64, time.time()   # 1024 as in the trainer; 4096 needs more than 24 GB
        for i in range(0, len(X), n):
            with autocast():
                out.append(cls(net, prep(X[i : i + n].to(dev))).float())
        out = torch.cat(out)
        if gpu:
            torch.cuda.synchronize()
        r["images_per_s"] = max(r.get("images_per_s", 0), round(len(X) / (time.time() - t1)))
        return out

    @torch.no_grad()
    def knn(bank, yb, q, yq, k=20, skip=None, T=0.07):
        """Right or wrong per query, the trainer's k-NN; skip: one bank image per query that may not vote."""
        bank, q, out, nc = F.normalize(bank, dim=1), F.normalize(q, dim=1), [], int(yb.max()) + 1
        for i in range(0, len(q), 500):
            sim = q[i : i + 500] @ bank.T
            if skip is not None:
                sim[torch.arange(len(sim), device=dev), skip[i : i + 500]] = -2
            sim, idx = sim.topk(k, dim=1)
            votes = torch.zeros(len(sim), nc, device=dev).scatter_add_(1, yb[idx], (sim / T).exp())
            out.append(votes.argmax(1) == yq[i : i + 500])
        return torch.cat(out)

    def linear(ftr, ytr, fte, yte):
        """The trainer's linear probe (AdamW, 50 epochs of 1024); small datasets get smaller batches and at least 2,000 steps."""
        torch.manual_seed(0)
        n, bs = len(ftr), min(1024, len(ftr) // 8)
        epochs = max(50, math.ceil(2000 / (n // bs)))
        mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
        ftr, fte = (ftr - mu) / sd, (fte - mu) / sd
        clf = torch.nn.Linear(ftr.shape[1], int(ytr.max()) + 1).to(dev)
        o = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=5e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, epochs * (n // bs))
        for _ in range(epochs):
            perm = torch.randperm(n, device=dev)
            for i in range(0, n - bs + 1, bs):
                j = perm[i : i + bs]
                loss = F.cross_entropy(clf(ftr[j]), ytr[j])
                o.zero_grad(set_to_none=True)
                loss.backward()
                o.step()
                sch.step()
        with torch.no_grad():
            return clf(fte).argmax(1) == yte

    def matched():
        """Once for all models: a fixed order of the validation images, five training images of the same class for each, which of
        them have a near-copy among the training images, and the k-NN of raw pixels."""
        p = f"{OUT}/matched.pt"
        if os.path.exists(p):
            return torch.load(p, map_location=dev)
        g = torch.Generator().manual_seed(0)
        va = torch.randperm(len(Xva), generator=g)
        tr, yv, yt = torch.zeros(len(va), 5, dtype=torch.long), Yva.cpu()[va], Ytr.cpu()
        for c in yv.unique():
            row, pool = (yv == c).nonzero()[:, 0], (yt == c).nonzero()[:, 0]
            tr[row] = pool[torch.randperm(len(pool), generator=g)[: 5 * len(row)]].view(-1, 5)
        va, tr = va.to(dev), tr.to(dev)

        def small(X, px, flip=False):
            x = torch.cat([F.adaptive_avg_pool2d(X[i : i + 4096].float() / 255, px) for i in range(0, len(X), 4096)])
            x = (x.flip(-1) if flip else x).flatten(1)
            return F.normalize(x - x.mean(1, keepdim=True), dim=1)
        bank, r = small(Xtr, 16), dict(va=va, tr=tr)
        for k, X, skip in (("va", Xva[va], tr[:, 0]), ("tr", Xtr[tr.flatten()], tr.flatten())):
            best = torch.full((len(X),), -1.0, device=dev)
            for flip in (False, True):
                q = small(X, 16, flip)
                for i in range(0, len(q), 500):
                    sim = q[i : i + 500] @ bank.T
                    sim[torch.arange(len(sim), device=dev), skip[i : i + 500]] = -2
                    s, j = sim.max(1)
                    best[i : i + 500] = torch.maximum(best[i : i + 500], s)
            r[f"copy_{k}"] = best
        r["pix_va"] = knn(bank, Ytr, small(Xva[va], 16), Yva[va], skip=tr[:, 0])
        r["pix_tr"] = knn(bank, Ytr, bank[tr.flatten()], Ytr[tr.flatten()], skip=tr.flatten())
        torch.save(r, p + ".tmp")
        os.replace(p + ".tmp", p)
        return r

    mt = matched()
    va, tr = mt["va"], mt["tr"]
    r = dict(name=name, title=m["title"], epoch=m["epoch"], kind="dinov3" if dino else "lejepa", precision="ternary" if tern else "full precision",
             teacher="the frozen full-precision model" if frozen else "its own running average" if dino else "none", device=torch.cuda.get_device_name() if gpu else "cpu")
    H, pct = {}, lambda h: 100 * h.float().mean().item()

    # 1 and 2: the student and, if it has one of its own, its running average
    for who, net in nets.items():
        if net is None:
            continue
        ftr, fva = feats(net, Xtr, center), feats(net, Xva, center)
        H[f"{who}/in100/knn"] = knn(ftr, Ytr, fva, Yva)
        H[f"{who}/in100/lin"] = linear(ftr, Ytr, fva, Yva)
        H[f"{who}/unseen"] = knn(ftr, Ytr, fva[va], Yva[va], skip=tr[:, 0])
        H[f"{who}/seen"] = knn(ftr, Ytr, ftr[tr.flatten()], Ytr[tr.flatten()], skip=tr.flatten())
        print(who, "ImageNet-100: k-NN %.2f, linear %.2f; training images %.2f, validation images %.2f" % tuple(
            pct(H[f"{who}/{k}"]) for k in ("in100/knn", "in100/lin", "seen", "unseen")), f"({r['images_per_s']} images/s, {time.time() - t0:.0f} s)", flush=True)
        for d in SETS:
            x = {s: torch.from_numpy(np.load(f"{EXTRA}/data/{d}_{s}_x.npy")) for s in ("train", "test")}
            y = {s: torch.from_numpy(np.load(f"{EXTRA}/data/{d}_{s}_y.npy")).to(dev) for s in ("train", "test")}
            f = {s: feats(net, x[s], lambda u: sys.modules["core"].norm(F.interpolate(u.float() / 255, size=(64, 64), mode="bicubic", align_corners=False).clamp(0, 1)))
                 for s in x}
            H[f"{who}/{d}/knn"] = knn(f["train"], y["train"], f["test"], y["test"], k=min(20, int(y["train"].bincount().min())))
            H[f"{who}/{d}/lin"] = linear(f["train"], y["train"], f["test"], y["test"])
            print(who, f"{SETS[d]}: k-NN {pct(H[f'{who}/{d}/knn']):.2f}, linear {pct(H[f'{who}/{d}/lin']):.2f} ({time.time() - t0:.0f} s)", flush=True)
    r["accuracy"] = {k: pct(h) for k, h in H.items()}

    # 3: the self-supervised loss
    def dino_loss3(u8, step):
        """One step of the trainer's --recipe v3 loop without the update: its crops, masks, Sinkhorn-Knopp targets, losses3."""
        args, tt = ns["args"], ns["args"].tt1 if m["epoch"] >= 0.3 * ns["args"].epochs else ns["teacher_temp"](m["epoch"])
        glob_, loc = ns["multicrop3"](u8)
        masks = torch.from_numpy(ns["collate_masks"](step)).to(dev)
        idx = masks.flatten().nonzero().flatten()
        mw = (1 / masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(masks)[masks]
        with autocast():
            _, tc, tpatch = teacher(glob_, None, idx)
        td, ti = ns["sinkhorn"](tc, tt).unflatten(0, (2, args.bs)), ns["sinkhorn"](tpatch, tt)
        with autocast():
            c, gd, gi = student(glob_, masks, idx)
            ld = student(loc)
        lg, terms = ns["losses3"](td, ti, c, gd, gi, masks=masks, mw=mw)
        ll, more = ns["losses3"](td, ld=ld)
        return dict(loss=lg + ll, **terms, **more)

    def lejepa_loss(u8, step):
        with autocast():
            loss, terms = ns["model"].loss(u8, m["epoch"] - 1, step)
        return dict(loss=loss, pred=terms["pred"], sigreg=terms["sigreg"])
    if a.get("dual"):
        ns["set_qflags"](True)
    for net in (student, teacher) if dino else (ns["model"],):
        net.train()   # drop path as in training, the same draws for both sides
    bs = ns["args"].bs
    L = {"seen": [], "unseen": []}
    with torch.no_grad():
        for b in range(len(va) // bs):
            s = slice(b * bs, (b + 1) * bs)
            for side in L:
                draws = []
                for draw in range(2 if gpu else 1):
                    torch.manual_seed(10**6 + 2 * b + draw)   # the CPU's and the GPU's generator
                    u8 = Xva[va[s]] if side == "unseen" else Xtr[tr[s, draw]]
                    draws.append({k: v.item() for k, v in (dino_loss3 if dino else lejepa_loss)(u8, 10**6 + 2 * b + draw).items()})
                L[side].append({k: sum(d[k] for d in draws) / len(draws) for k in draws[0]})
    r["loss"] = {side: {k: [round(d[k], 5) for d in L[side]] for k in L[side][0]} for side in L}
    r["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1) if gpu else 0
    r["seconds"] = round(time.time() - t0)
    torch.save({k: h.cpu() for k, h in H.items()}, f"{OUT}/{name}.pt")
    json.dump(r, open(f"{OUT}/{name}.tmp", "w"), indent=1)
    os.replace(f"{OUT}/{name}.tmp", f"{OUT}/{name}.json")   # last: this file marks the model as done
    print(f"done in {r['seconds']} s, peak GPU memory {r['peak_gb']} GB", flush=True)


def complete(r):
    """The model at the end of its run, not a checkpoint from the middle."""
    end = {e["name"]: e["stops"][-1] for e in json.load(open(f"{ROOT}/experiments.json"))}
    for k in KNOWN:
        end[k[0]] = max(k[1], end.get(k[0], 0))
    return r["epoch"] >= end.get(r["title"], 0)


def table():
    import torch
    R = [json.load(open(p)) for p in glob.glob(f"{OUT}/*.json")]
    if not R:
        return "No results yet."
    order = [k[0] for k in KNOWN]
    R.sort(key=lambda r: (r["kind"], order.index(r["title"]) if r["title"] in order else 99, r["title"], r["epoch"]))
    H = {r["name"]: {k: h.float() * 100 for k, h in torch.load(f"{OUT}/{r['name']}.pt").items()} for r in R}
    M = torch.load(f"{OUT}/matched.pt", map_location="cpu")
    out = []

    def rows(head, body):
        w = [max(len(str(x[i])) for x in [head] + body) for i in range(len(head))]
        for x in [head] + body:
            out.append("  ".join(str(c).ljust(w[i]) if i == 0 else str(c).rjust(w[i]) for i, c in enumerate(x)))
        out.append("")

    def ms(x):   # mean and its standard error
        return x.mean().item(), x.std().item() / math.sqrt(len(x))

    def gap(h, who, keep=None):
        s, u = h[f"{who}/seen"].view(-1, 5), h[f"{who}/unseen"]
        if keep is None:
            d = s.mean(1) - u
            return s.mean().item(), u.mean().item(), *ms(d)
        (a, ea), (b, eb) = ms(s.flatten()[keep[0]]), ms(u[keep[1]])
        return a, b, a - b, math.hypot(ea, eb)

    def lossgap(r):
        s, u = (torch.tensor(r["loss"][k]["loss"]) for k in ("seen", "unseen"))
        return s.mean().item(), u.mean().item(), *ms(u - s)

    def transfer(h, who, ro):
        return sum(h[f"{who}/{d}/{ro}"].mean().item() for d in SETS) / len(SETS)
    label = lambda r: f"{r['title']}, epoch {r['epoch']}"
    pm = lambda v, e, n=1: f"{v:+.{n}f} ± {e:.{n}f}"
    keep = M["copy_tr"] <= 0.95, M["copy_va"] <= 0.95
    for who, text in (("student", "the trained model (student)"), ("average", "its running average (teacher), for models that have their own")):
        S = [r for r in R if f"{who}/seen" in H[r["name"]]]
        if S:
            out.append(f"1. OTHER DATA, {text}: k-NN / linear, %")
            rows(["", "ImageNet-100", *SETS.values(), "mean of the 5"], [[label(r), *("%.1f / %.1f" % tuple(H[r["name"]][f"{who}/{d}/{x}"].mean() for x in ("knn", "lin"))
                 for d in ("in100", *SETS)), "%.1f / %.1f" % (transfer(H[r["name"]], who, "knn"), transfer(H[r["name"]], who, "lin"))] for r in S])
    out.append(f"2. SEEN OR UNSEEN, k-NN on ImageNet-100, %. {(~keep[0]).float().mean() * 100:.1f}% of the training and {(~keep[1]).float().mean() * 100:.1f}% of the "
               "validation queries have a near-copy in the bank; last column without them")
    pix = {"p/seen": M["pix_tr"].float() * 100, "p/unseen": M["pix_va"].float() * 100}
    G = [("raw pixels (memorised nothing)", pix, "p")] + [(label(r) + t, H[r["name"]], w) for r in R for w, t in (("student", ""), ("average", ", running average"))
                                                         if f"{w}/seen" in H[r["name"]]]
    rows(["", "training images", "validation images", "gap", "gap without near-copies"],
         [[t, "%.1f" % g[0], "%.1f" % g[1], pm(*g[2:]), pm(*gap(h, w, keep)[2:])] for t, h, w in G for g in [gap(h, w)]])
    out.append("3. OWN LOSS on training and validation images (same crops, masks and random numbers). Levels are not comparable between models with different teachers")
    rows(["", "training images", "validation images", "gap", "gap, % of the loss", "teacher"],
         [[label(r), f"{g[0]:.4f}", f"{g[1]:.4f}", pm(g[2], g[3], 4), pm(100 * g[2] / g[0], 100 * g[3] / g[0], 2), r["teacher"]] for r in R for g in [lossgap(r)]])
    last = {}
    for r in R:
        last[r["title"]] = max(r, last.get(r["title"], r), key=lambda x: x["epoch"])
    body = []
    for x, y in PAIRS:
        if x in last and y in last and complete(last[x]) and complete(last[y]):
            hx, hy = H[last[x]["name"]], H[last[y]["name"]]
            line = [f"{x} (epoch {last[x]['epoch']}) minus {y} ({last[y]['epoch']})"]
            for ro in ("knn", "lin"):
                line.append(pm(*ms(hx[f"student/in100/{ro}"] - hy[f"student/in100/{ro}"])))
                d = [ms(hx[f"student/{s}/{ro}"] - hy[f"student/{s}/{ro}"]) for s in SETS]
                line += [pm(sum(v for v, _ in d) / len(d), math.sqrt(sum(e * e for _, e in d)) / len(d)), f"{sum(v > 0 for v, _ in d)} of {len(d)}"]
            gx, gy = (h["student/seen"].view(-1, 5).mean(1) - h["student/unseen"] for h in (hx, hy))
            body.append(line + [pm(*ms(gx - gy))])
    if body:
        out.append("4. IS THE GAIN SPECIFIC TO IMAGENET-100? Differences in points between trained models, same images (paired)")
        rows(["", "ImageNet-100 k-NN", "5 datasets k-NN", "better on", "ImageNet-100 linear", "5 datasets linear", "better on", "seen-unseen gap"], body)
    last = {t: r for t, r in last.items() if complete(r)}
    if len(last) > 3:
        rk = lambda v: torch.tensor(v).argsort().argsort().float()
        L = [H[r["name"]] for r in last.values()]
        c = [torch.corrcoef(torch.stack([rk([h[f"student/in100/{ro}"].mean().item() for h in L]), rk([transfer(h, "student", ro) for h in L])]))[0, 1].item() for ro in ("knn", "lin")]
        out.append(f"Rank correlation over the {len(L)} finished models between ImageNet-100 and the mean of the 5 datasets: k-NN {c[0]:.2f}, linear {c[1]:.2f} (1 = same order)")
    out.append("± = one standard error from the choice of images. Each model was trained once, so the luck of a training run is not included.")
    return "\n".join(out)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(OUT, exist_ok=True)
    ALL, want = models(), sys.argv[1:]
    if want[:1] == ["--list"]:
        for n, m in ALL.items():
            if m["url"] and not m["ckpt"].startswith(RUNS):
                print(n, m["url"], m["file"], m["sha"])
    elif want[:1] == ["--one"]:
        score(want[1], ALL[want[1]])
    else:
        bad = [f"{n}: no such model" for n in want if n not in ALL]
        for n, m in ALL.items():
            if want and n not in want or os.path.exists(f"{OUT}/{n}.json"):
                continue
            if not os.path.exists(m["ckpt"]):
                bad.append(f"{n}: checkpoint missing ({m['ckpt']})")
                continue
            print(f"== {n}: {m['title']}, epoch {m['epoch']}   {time.strftime('%H:%M:%S')}", flush=True)
            if subprocess.run([sys.executable, "overfit.py", "--one", n]).returncode:   # its own process: one broken checkpoint stops nothing
                bad.append(f"{n}: FAILED, see the error above")
        t = table()
        open(f"{OUT}/table.txt", "w").write(t + "\n")
        print(t)
        for b in bad:
            print("SKIPPED", b)
        sys.exit(not glob.glob(f"{OUT}/*.json"))
