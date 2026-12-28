"""LeJEPA (Balestriero & LeCun 2025, arXiv 2511.08544), Algorithms 1 and 2: no teacher, no EMA, no stop-gradient.
Every view's projected CLS embedding predicts the mean of the global views' embeddings; SIGReg (Epps-Pulley over
random unit directions, resampled every step) pulls each view's embedding distribution toward an isotropic Gaussian.
loss = (1 - lamb) * pred + lamb * sigreg. Projector: full precision in every arm (as in the official minimal code,
3 layers to 2048, 2048, proj_dim with BatchNorm and ReLU).
With a frozen full-precision model (train.py --tckpt): every view's embedding predicts the mean of the frozen model's two
global embeddings, same squared error, no SIGReg (the target is fixed). LeJEPA's own terms are then only logged."""
import torch
import torch.nn as nn

from core import multicrop

NAME, EMA, POOL = "LeJEPA", False, "cls"
DEFAULTS = dict(lr=5e-4, beta2=0.999, wd=0.05, wd_end=0.05, dpr=0.1)
T = torch.linspace(-5, 5, 17)


def sigreg(z, slices):
    """Algorithm 1 for each view. z (V, N, K) -> mean over views and slices of the Epps-Pulley statistic."""
    with torch.autocast("cuda", enabled=False):
        z = z.float()
        A = torch.randn(z.shape[-1], slices, device=z.device)
        A = A / A.norm(p=2, dim=0)
        t = T.to(z.device)
        w = torch.exp(-0.5 * t ** 2)
        xt = (z @ A).unsqueeze(-1) * t                        # (V, N, M, T)
        re, im = xt.cos().mean(1), xt.sin().mean(1)           # empirical characteristic function (V, M, T)
        err = ((re - w) ** 2 + im ** 2) * w
        return (torch.trapz(err, t, dim=-1) * z.shape[1]).mean()


class LeJEPA(nn.Module):
    def __init__(self, a, enc):
        super().__init__()
        self.a, self.enc = a, enc
        self.proj = nn.Sequential(nn.Linear(a.dim, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
                                  nn.Linear(2048, 2048), nn.BatchNorm1d(2048), nn.ReLU(), nn.Linear(2048, a.proj_dim))
        self.online, self.heads, self.frozen = None, [self.proj], None

    def loss(self, u8, ep, step):
        g, l = multicrop(u8, self.a)
        B = u8.shape[0]
        z = self.proj(torch.cat([self.enc(g)[:, 0], self.enc(l)[:, 0]])).float().view(2 + self.a.nlocal, B, -1)
        own = z if self.frozen is None else z.detach()
        pred = (own[:2].mean(0) - own).square().mean()
        sig = sigreg(own, self.a.slices)
        loss = (1 - self.a.lamb) * pred + self.a.lamb * sig
        ld = dict(pred=pred.detach(), sigreg=sig.detach(), t_std=z.detach().std(1).mean())
        if self.frozen is not None:
            with torch.no_grad():
                t = self.frozen.proj(self.frozen.enc(g)[:, 0]).float().view(2, B, -1).mean(0)
            ld["own_loss"], loss = loss, (t - z).square().mean()
        return loss, ld


def build(a, enc):
    return LeJEPA(a, enc)
