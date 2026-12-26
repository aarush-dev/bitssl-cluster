"""Shared core for bitssl, copied from BitDINO's train.py (recipe v2): ternary BitLinear with 8-bit activations,
ViT-S/8, GPU augmentations, data, k-NN / RankMe / linear probe. Only the ternary path of BitDINO is kept."""
import math, os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

dev = "cuda"
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


# ---------------- quantization (BitDINO, per-tensor absmean ternary) ----------------
def ste(w, q):
    return w + (q - w).detach()


def ste_clip(w, q):
    """Hard-tanh STE (BinaryConnect / XNOR): forward q, gradient only where |w| <= s (s = quant_w's absmean scale)."""
    s = w.detach().abs().mean().clamp(min=1e-5)
    return q.detach() + (w - w.detach()) * (w.detach().abs() <= s)


def quant_w(w):
    s = w.abs().mean().clamp(min=1e-5)
    return (w / s).round().clamp(-1, 1) * s


def codes(w):
    return (w / w.abs().mean().clamp(min=1e-5)).round().clamp(-1, 1).to(torch.int8)


def quant_a8(x):
    s = 127.0 / x.abs().amax(-1, keepdim=True).clamp(min=1e-5)
    return (x * s).round().clamp(-128, 127) / s


def mech_w(w, mode, d=None):
    """Teacher-only weight forwards of bitssl/mech (no gradient flows through a teacher). s = quant_w's absmean scale.
    noise: Q(W) + d * ||W - Q(W)||_F, d a fixed unit-norm Gaussian direction; rescaled: W * ||Q(W)||_F / ||W||_F;
    clipped: W clamped to the ternary range [-s, s]; qk-rescaled (qkv only): the q and k row blocks of W each scaled
    to the Frobenius norm of the same rows of Q(W), the v rows left latent."""
    q = quant_w(w)
    if mode == "noise":
        return q + d * (w - q).norm()
    if mode == "rescaled":
        return w * (q.norm() / w.norm())
    if mode == "clipped":
        s = w.abs().mean().clamp(min=1e-5)
        return w.clamp(-s, s)
    if mode == "qk-rescaled":
        D = w.shape[0] // 3
        return torch.cat([w[:D] * (q[:D].norm() / w[:D].norm()), w[D : 2 * D] * (q[D : 2 * D].norm() / w[D : 2 * D].norm()),
                          w[2 * D :]])
    raise ValueError(mode)


class BitLinear(nn.Linear):
    """BitNet-style linear: parameter-free RMSNorm, then optional 8-bit per-token activations and ternary weights.
    The FP control keeps the norm so it has the same architecture."""

    bits, a8, clip, pq, pq_norm = "fp", False, False, 0.0, False   # --ste_clip, --pq / --dual, --pq_norm: student only
    split = 0.0   # --split f (student only): in training, the first f of the batch's rows ternary, the rest full precision
    lora, sw = False, False   # add_private: --fp_lora, --switch
    line = False   # --line (student): the --pq branch forwards the point alpha of W -> Q(W), qflag only picks 8-bit activations

    def fp_w(self):
        return self.weight + self.U @ self.V if self.lora else self.weight

    def q_w(self):
        w = ste(self.weight, quant_w(self.weight))
        return w * self.gain[:, None] if self.sw else w

    def forward(self, x):
        x = F.rms_norm(x, (x.shape[-1],))
        if self.a8:
            x = ste(x, quant_a8(x))
        if self.split and self.training:   # one pass, both precisions: rows [:k] ternary (+ 8-bit activations), [k:] latent
            k = round(self.split * x.shape[0])
            xt = x[:k] if self.a8 else ste(x[:k], quant_a8(x[:k]))
            return torch.cat([F.linear(xt, ste(self.weight, quant_w(self.weight)), self.bias),
                              F.linear(x[k:], self.weight, self.bias)])
        if self.pq and self.training:   # --pq: this step's draw (qflag) picks the rounded forward, else the latent one
            r = self.qflag
            if not self.a8:   # full-precision student: its rounded forward also has the teacher's 8-bit activations
                x = torch.where(r, ste(x, quant_a8(x)), x)
            w = self.fp_w()
            if self.pq_norm:   # --pq_norm: latent branch at ||Q(w)||_F (scale detached), so a switch changes direction, not gain
                w = w * (quant_w(w).norm() / w.norm()).detach()
            if self.line:
                return F.linear(x, w + self.alpha * (self.q_w() - w), self.bias)
            return F.linear(x, torch.where(r, self.q_w(), w), torch.where(r, self.bias_t, self.bias) if self.sw else self.bias)
        if self.bits == "fp":
            w = self.fp_w()
        elif self.bits == "t" and self.clip:
            w = ste_clip(self.weight, quant_w(self.weight))
        elif self.bits == "t":
            w = self.q_w()
        elif self.bits == "line":   # teacher, --line: the student's point on its own segment
            w = self.fp_w()
            w = w + self.alpha * (quant_w(self.weight) - w)
        else:
            w = mech_w(self.weight, self.bits, getattr(self, "noise_dir", None))
        return F.linear(x, w, self.bias_t if self.sw and self.bits == "t" else self.bias)


class SwitchNorm(nn.LayerNorm):
    """--switch: LayerNorm with one affine per precision (weight, bias full precision; weight_t, bias_t ternary). The
    precision follows BitLinear's: the student's qflag in training, else bits."""

    bits, a8, pq, pq_norm = "fp", False, 0.0, False

    def forward(self, x):
        t = self.qflag if self.pq and self.training else self.bits == "t"
        if isinstance(t, bool):
            w, b = (self.weight_t, self.bias_t) if t else (self.weight, self.bias)
        else:
            w, b = torch.where(t, self.weight_t, self.weight), torch.where(t, self.bias_t, self.bias)
        return F.layer_norm(x, self.normalized_shape, w, b, self.eps)


def add_private(e, L, rank, switch, g):
    """Precision-private parameters of encoder e, after init; g is an own generator, so the run's RNG stream is unchanged.
    rank (--fp_lora): every L gets U @ V, added to the weights by its full-precision forward only (LoRA init: U zero,
    V Kaiming). switch (--switch): every L a ternary copy of its bias and a per-output-channel gain, init 1, multiplying
    its ternary weights (LSQ's learned scale; LSQ's gradient scale is a no-op under Adam, so left out); every LayerNorm
    a ternary copy of its affine."""
    for m in e.modules():
        if isinstance(m, L) and rank:
            m.lora = True
            m.U = nn.Parameter(torch.zeros(m.out_features, rank, device=dev))
            m.V = nn.Parameter(nn.init.kaiming_uniform_(torch.empty(rank, m.in_features, device=dev), a=math.sqrt(5), generator=g))
        if isinstance(m, L) and switch:
            m.sw = True
            m.bias_t, m.gain = nn.Parameter(m.bias.detach().clone()), nn.Parameter(torch.ones(m.out_features, device=dev))
        if isinstance(m, nn.LayerNorm) and switch:
            m.__class__ = SwitchNorm
            m.weight_t, m.bias_t = nn.Parameter(m.weight.detach().clone()), nn.Parameter(m.bias.detach().clone())


def in_band(w, band):
    """--route: weights within band * s of the threshold |w| = s / 2 of Q(w), s = quant_w's absmean scale."""
    return (w.abs() / w.abs().mean().clamp(min=1e-5) - 0.5).abs() < band


@torch.no_grad()
def band_share(ms, band):
    """Share of the weights of BitLinears ms inside the band."""
    return sum(in_band(m.weight, band).sum().item() for m in ms) / sum(m.weight.numel() for m in ms)


def routed_backward(ms, lf, lt, mode, band):
    """--route: backward of the full-precision loss lf and the ternary loss lt (weighted; None = no such pass this step,
    --alt) kept apart on the weights of BitLinears ms, then combined per weight by the band mask of the current weights.
    mode 1: interior weights get lf's gradient, band weights lt's. mode 2: interior lf's, band both. Every other parameter
    sums, as one backward on the sum would. The two graphs are independent, so neither needs retaining."""
    gf, gt = None, None
    if lf is not None:
        lf.backward()
        gf = [m.weight.grad for m in ms]
        for m in ms:
            m.weight.grad = None
    if lt is not None:
        lt.backward()
        gt = [m.weight.grad for m in ms]
    with torch.no_grad():
        for i, m in enumerate(ms):
            k = in_band(m.weight, band)
            g = 0.0
            if gf is not None:
                g = gf[i] * ~k if mode == 1 else gf[i]
            if gt is not None:
                g = g + gt[i] * k
            m.weight.grad = g


def secant_backward(ms, lf, lt, dual):
    """--secant: one backward per pass, gradients summed as usual, and per BitLinear of ms the curvature along the segment
    between the two forwards, c = (g_t - g_fp) . D / ||D||^2, D = Q(W) - W_fp (lt carries the weight dual, undone here)."""
    lf.backward()
    gf = [m.weight.grad for m in ms]
    for m in ms:
        m.weight.grad = None
    lt.backward()
    c = []
    with torch.no_grad():
        for m, f in zip(ms, gf):
            t = m.weight.grad
            d = quant_w(m.weight) - m.fp_w()
            c.append(((t / dual - f) * d).sum() / d.pow(2).sum())
            m.weight.grad = f + t
    return torch.stack(c)


def set_line(ms, g):
    """--line: one draw per step from own generator g, 1/3 exactly 0, 1/3 exactly 1, 1/3 uniform; the same alpha on every BitLinear
    in ms (student and teacher). A tensor, as qflag: torch.compile reads it as an input and doesn't recompile."""
    r = torch.rand((), generator=g).item()
    a = 0.0 if r < 1 / 3 else 1.0 if r < 2 / 3 else torch.rand((), generator=g).item()
    t = torch.full((), a, device=dev)
    for m in ms:
        m.alpha = t
    return a


@torch.no_grad()
def cell_log(ms, s0):
    """Each epoch, mean over BitLinears ms: s / s at init (s0, from cell_scale), zero-code share, ||W||_F / ||Q(W)||_F, share of |w| > s."""
    r, sc = dict(zero_share=0.0, wq_norm=0.0, beyond_s=0.0), cell_scale(ms)
    for m, s in zip(ms, sc):
        w = m.weight
        r["zero_share"] += (w.abs() < s / 2).float().mean().item()
        r["wq_norm"] += (w.norm() / quant_w(w).norm()).item()
        r["beyond_s"] += (w.abs() > s).float().mean().item()
    r = {k: v / len(ms) for k, v in r.items()}
    r["s_rel"] = sum(a / b for a, b in zip(sc, s0)) / len(ms)
    return r


def cell_scale(ms):
    return [m.weight.detach().abs().mean().clamp(min=1e-5).item() for m in ms]


@torch.no_grad()
def lora_rel(e, L):
    """--fp_lora: is the correction used? Per L of e, ||U @ V||_F relative to ||W||_F and to ||W - Q(W)||_F."""
    rw, rq = [], []
    for m in e.modules():
        if isinstance(m, L):
            uv = (m.U @ m.V).norm()
            rw.append((uv / m.weight.norm()).item())
            rq.append((uv / (m.weight - quant_w(m.weight)).norm()).item())
    return rw, rq


def set_pq(e, p, norm=False):
    """--pq p (student only): each BitLinear gets a bool flag, redrawn every step by draw_pq; in training it forwards
    ternary-rounded weights (STE) when the flag is set, else its latent / full-precision weights. Eval is unchanged.
    --dual passes p = 1 and sets every flag per pass with set_qflags instead. norm: --pq_norm."""
    for m in e.modules():
        if isinstance(m, (BitLinear, SwitchNorm)):
            m.pq, m.pq_norm = p, norm
            m.register_buffer("qflag", torch.zeros((), dtype=torch.bool, device=dev), persistent=False)


QON, QOFF = torch.ones((), dtype=torch.bool, device=dev), torch.zeros((), dtype=torch.bool, device=dev)


def set_qflags(e, rounded):
    """--dual: every BitLinear of e rounded (True) or latent (False) for the next forward. Swaps the flag tensor rather
    than writing into it, so the first pass's saved flags are intact at backward."""
    for m in e.modules():
        if isinstance(m, (BitLinear, SwitchNorm)):
            m.qflag = QON if rounded else QOFF


@torch.no_grad()
def draw_pq(e, g):
    """One draw per BitLinear per step from its own generator g, so batches and masks match the runs without --pq.
    A tensor flag, not a Python bool: torch.compile reads it as an input and doesn't recompile."""
    ms = [m for m in e.modules() if isinstance(m, BitLinear)]
    r = torch.rand(len(ms), generator=g, device=dev) < ms[0].pq
    for m, v in zip(ms, r):
        m.qflag.copy_(v)


def set_bits(model, bits, a8):
    for m in model.modules():
        if isinstance(m, (BitLinear, SwitchNorm)):
            m.bits, m.a8 = bits, a8


# ---------------- model ----------------
class HMLP(nn.Module):
    """--stem hmlp (Touvron et al., 2203.09795): patch 8 in two non-overlapping stages, so patches stay independent and
    masking commutes with the stem. LayerNorm, not BN. Full precision in every forward, as the patch embedding."""

    def __init__(self, d):
        super().__init__()
        self.c1, self.n1, self.c2, self.n2 = nn.Conv2d(3, 48, 4, 4), nn.LayerNorm(48), nn.Conv2d(48, d, 2, 2), nn.LayerNorm(d)

    def forward(self, x):
        x = F.gelu(self.n1(self.c1(x).movedim(1, -1))).movedim(-1, 1)
        return self.n2(self.c2(x).movedim(1, -1)).movedim(-1, 1)


class Block(nn.Module):
    """Pre-norm transformer block. L=BitLinear in the encoder; heads (predictor, decoder) pass L=nn.Linear.
    kmask (B, N) bool, True = token may be attended to: padded tokens are invisible to every query.
    ffn swiglu (--ffn, 2002.05202): fc3(silu(fc1(x)) * fc2(x)) at hidden 8d / 3, the weights of the 4d GELU MLP.
    bnorm (--branch_norm): one LayerNorm at the end of each residual branch, shared by both forwards."""

    def __init__(self, d, h, dpr, L=BitLinear, ffn="gelu", bnorm=0):
        super().__init__()
        self.h, self.dpr, self.swiglu = h, dpr, ffn == "swiglu"
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = L(d, 3 * d), L(d, d)
        if self.swiglu:
            self.fc1, self.fc2, self.fc3 = L(d, 8 * d // 3), L(d, 8 * d // 3), L(8 * d // 3, d)
        else:
            self.fc1, self.fc2 = L(d, 4 * d), L(4 * d, d)
        self.n3, self.n4 = (nn.LayerNorm(d), nn.LayerNorm(d)) if bnorm else (nn.Identity(), nn.Identity())

    def drop(self, x):
        if not self.training or self.dpr == 0:
            return x
        keep = torch.rand(x.shape[0], 1, 1, device=x.device) >= self.dpr
        return x * keep / (1 - self.dpr)

    def forward(self, x, kmask=None):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        am = None if kmask is None else kmask[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=am).transpose(1, 2).reshape(B, N, D)
        x = x + self.drop(self.n3(self.proj(a)))
        y = self.n2(x)
        y = self.fc3(F.silu(self.fc1(y)) * self.fc2(y)) if self.swiglu else self.fc2(F.gelu(self.fc1(y)))
        return x + self.drop(self.n4(y))


class ViT(nn.Module):
    """BitDINO's ViT. forward returns all normed tokens (B, 1 + K, D), CLS first.
    keep (B, K): patch indices to feed (masked methods); kmask (B, K): False marks padding among them."""

    def __init__(self, a, dpr):
        super().__init__()
        stem, ffn, bnorm = getattr(a, "stem", "linear"), getattr(a, "ffn", "gelu"), getattr(a, "branch_norm", 0)   # old args.json lack them
        assert stem != "hmlp" or a.patch == 8, "--stem hmlp: patch 8"
        self.embed = HMLP(a.dim) if stem == "hmlp" else nn.Conv2d(3, a.dim, a.patch, a.patch)
        self.g = a.gres // a.patch
        self.cls = nn.Parameter(torch.zeros(1, 1, a.dim))
        self.pos = nn.Parameter(torch.randn(1, 1 + self.g * self.g, a.dim) * 0.02)
        self.blocks = nn.ModuleList([Block(a.dim, a.heads, dpr * i / (a.depth - 1), ffn=ffn, bnorm=bnorm) for i in range(a.depth)])
        self.norm = nn.LayerNorm(a.dim)

    def pos_for(self, g):
        if g == self.g:
            return self.pos
        grid = self.pos[:, 1:].reshape(1, self.g, self.g, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(g, g), mode="bicubic", align_corners=False)
        return torch.cat([self.pos[:, :1], grid.flatten(2).transpose(1, 2)], 1)

    def forward(self, x, keep=None, kmask=None):
        x = self.embed(x)
        pos = self.pos_for(x.shape[-1])
        x = x.flatten(2).transpose(1, 2) + pos[:, 1:]
        if keep is not None:
            x = torch.gather(x, 1, keep[..., None].expand(-1, -1, x.shape[-1]))
        x = torch.cat([(self.cls + pos[:, :1]).expand(x.shape[0], -1, -1), x], 1)
        if kmask is not None:
            kmask = F.pad(kmask, (1, 0), value=True)
        for b in self.blocks:
            x = b(x, kmask)
        return self.norm(x)


def init(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def sincos_2d(dim, g):
    """Fixed 2D sin-cos position embedding (g*g, dim), as in MAE / I-JEPA heads."""
    y, x = torch.meshgrid(torch.arange(g, dtype=torch.float32), torch.arange(g, dtype=torch.float32), indexing="ij")
    om = 1.0 / 10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4))
    out = [f(c.flatten()[:, None] * om[None]) for c in (y, x) for f in (torch.sin, torch.cos)]
    return torch.cat(out, 1)


# ---------------- GPU augmentation (BitDINO) ----------------
def rrc(x, out, smin, smax):
    # torchvision RandomResizedCrop semantics (+ horizontal flip): redraw (area, ratio) pairs that don't fit, 10 tries
    B = x.shape[0]
    w = torch.ones(B, device=dev)
    h = torch.ones(B, device=dev)
    todo = torch.ones(B, dtype=torch.bool, device=dev)
    for _ in range(10):
        area = torch.empty(B, device=dev).uniform_(smin, smax)
        r = torch.empty(B, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3)).exp()
        cw, ch = (area * r).sqrt(), (area / r).sqrt()
        ok = todo & (cw <= 1) & (ch <= 1)
        w, h = torch.where(ok, cw, w), torch.where(ok, ch, h)
        todo &= ~ok
    cx = (torch.rand(B, device=dev) * 2 - 1) * (1 - w)
    cy = (torch.rand(B, device=dev) * 2 - 1) * (1 - h)
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = w * flip, cx, h, cy
    grid = F.affine_grid(theta, (B, 3, out, out), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand_as(x)


def jitter(x, p=0.8):
    B = x.shape[0]
    on = (torch.rand(B, 1, 1, 1, device=dev) < p).float()
    u = lambda lo, hi: torch.empty(B, 1, 1, 1, device=dev).uniform_(lo, hi)
    y = x * u(0.6, 1.4)
    m = gray(y).mean((1, 2, 3), keepdim=True)
    y = (y - m) * u(0.6, 1.4) + m
    g = gray(y)
    y = ((y - g) * u(0.8, 1.2) + g).clamp(0, 1)
    y = on * y + (1 - on) * x
    gon = (torch.rand(B, 1, 1, 1, device=dev) < 0.2).float()
    return gon * gray(y) + (1 - gon) * y


def blur(x, p):
    B, C, H, W = x.shape
    k = 2 * (H // 20) + 1
    sigma = torch.empty(B, device=dev).uniform_(0.1, 2.0) * H / 224 * 2
    t = torch.arange(k, device=dev) - k // 2
    ker = torch.exp(-(t[None] ** 2) / (2 * sigma[:, None] ** 2))
    ker = (ker / ker.sum(1, keepdim=True)).repeat_interleave(C, 0)
    y = x.reshape(1, B * C, H, W)
    y = F.conv2d(F.pad(y, (k // 2, k // 2, 0, 0), mode="reflect"), ker[:, None, None, :], groups=B * C)
    y = F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode="reflect"), ker[:, None, :, None], groups=B * C)
    on = (torch.rand(B, 1, 1, 1, device=dev) < p).float()
    return on * y.reshape(B, C, H, W) + (1 - on) * x


def solarize(x, p):
    on = (torch.rand(x.shape[0], 1, 1, 1, device=dev) < p).float()
    return on * torch.where(x >= 0.5, 1 - x, x) + (1 - on) * x


norm = lambda x: (x - MEAN) / STD


def multicrop(u8, a):
    """BitDINO's 2 global + nlocal local crops: (2B, 3, gres, gres), (nlocal*B, 3, lres, lres)."""
    x = u8.float() / 255
    g1 = norm(blur(jitter(rrc(x, a.gres, a.gmin, 1.0)), 1.0))
    g2 = norm(solarize(blur(jitter(rrc(x, a.gres, a.gmin, 1.0)), 0.1), 0.2))
    loc = torch.cat([rrc(x, a.lres, 0.05, a.lmax) for _ in range(a.nlocal)])
    return torch.cat([g1, g2]), norm(blur(jitter(loc), 0.5))


def center(u8, gres):
    x = u8.float() / 255
    c = (x.shape[-1] - int(x.shape[-1] * 0.9)) // 2
    x = x[..., c : x.shape[-1] - c, c : x.shape[-1] - c]
    return norm(F.interpolate(x, size=(gres, gres), mode="bilinear", antialias=True, align_corners=False))


# ---------------- data ----------------
def fingerprint(X, w):
    """Exact-content hash of each uint8 image: an int64 random-weighted pixel sum, chunked to bound memory."""
    return torch.cat([(X[i : i + 2048].reshape(min(2048, X.shape[0] - i), -1).long() * w).sum(1)
                      for i in range(0, X.shape[0], 2048)])


def load_data(root):
    """BitDINO's ImageNet-100 arrays on the GPU. Strict split: any training image whose pixels equal a validation
    image is dropped, then the split is asserted disjoint."""
    Xtr = torch.from_numpy(np.load(f"{root}/train_x80.npy")).to(dev)
    Ytr = torch.from_numpy(np.load(f"{root}/train_y.npy").astype(np.int64)).to(dev)
    Xva = torch.from_numpy(np.load(f"{root}/validation_x80.npy")).to(dev)
    Yva = torch.from_numpy(np.load(f"{root}/validation_y.npy").astype(np.int64)).to(dev)
    w = torch.randint(1, 2**31, (Xtr[0].numel(),), device=dev, generator=torch.Generator(dev).manual_seed(1234))
    htr, hva = fingerprint(Xtr, w), fingerprint(Xva, w)
    dup = torch.isin(htr, hva)
    if dup.any():
        print(f"strict split: dropping {int(dup.sum())} training images identical to validation images", flush=True)
        Xtr, Ytr, htr = Xtr[~dup], Ytr[~dup], htr[~dup]
    assert not torch.isin(htr, hva).any(), "validation images in the training set"
    return Xtr, Ytr, Xva, Yva, int(dup.sum())


# ---------------- eval (BitDINO) ----------------
@torch.no_grad()
def knn(ftr, fva, Ytr, Yva, k=20, T=0.07):
    ftr, fva = F.normalize(ftr, dim=1), F.normalize(fva, dim=1)
    correct = 0
    for i in range(0, fva.shape[0], 500):
        sim, idx = (fva[i : i + 500] @ ftr.T).topk(k, dim=1)
        w = (sim / T).exp()
        votes = torch.zeros(sim.shape[0], 100, device=dev).scatter_add_(1, Ytr[idx], w)
        correct += (votes.argmax(1) == Yva[i : i + 500]).sum().item()
    return 100 * correct / fva.shape[0]


def rankme(f):
    s = torch.linalg.svdvals(f.float())
    pr = s / s.sum() + 1e-7
    return torch.exp(-(pr * pr.log()).sum()).item()


def linear_probe(ftr, fva, Ytr, Yva, epochs=50):
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    ftr, fva = (ftr - mu) / sd, (fva - mu) / sd
    clf = nn.Linear(ftr.shape[1], 100).to(dev)
    o = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, epochs * (ftr.shape[0] // 1024))
    for _ in range(epochs):
        perm = torch.randperm(ftr.shape[0], device=dev)
        for i in range(0, ftr.shape[0] - 1023, 1024):
            j = perm[i : i + 1024]
            loss = F.cross_entropy(clf(ftr[j]), Ytr[j])
            o.zero_grad(set_to_none=True)
            loss.backward()
            o.step()
            sch.step()
    with torch.no_grad():
        linear_probe.hits = clf(fva).argmax(1) == Yva   # per image, for paired differences (monitor_probe.py)
        return 100 * linear_probe.hits.float().mean().item()
