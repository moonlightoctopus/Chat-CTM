"""Soup3D: a continuous-time recurrent network whose neurons live in 3D space.

Design points (user's A-E):
  A  every neuron has an (x,y,z) position; connectivity strength is a smooth
     function of distance (learnable width), so geometry *is* the wiring.
  B  input is a raw continuous signal fed in at every time step - no tokens.
     Neurons are leaky integrators (continuous-time ODE, Euler-stepped).
  C  weights change during use (fast Hebbian trace H, slow persistent trace P).
     `consolidate()` is the "downtime" step: keep big changes, erase small ones.
  D  every neuron attenuates what it receives (gain < 1, learnable per neuron).
  E  fully recurrent: any neuron can feed any other, including itself and loops.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Soup3D(nn.Module):
    def __init__(self, n=96, n_in=8, n_out=4, sigma=0.6, g=0.9, lam=0.95,
                 plastic=True, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.n, self.n_in, self.n_out = n, n_in, n_out
        n_free = n - n_in - n_out
        # --- A: positions. inputs on the -x face, outputs on the +x face, rest in a ball
        free = torch.randn(n_free, 3, generator=gen)
        free = free / free.norm(dim=1, keepdim=True) * torch.rand(n_free, 1, generator=gen) ** (1 / 3)
        face = lambda x, k: torch.cat([torch.full((k, 1), x), torch.rand(k, 2, generator=gen) - 0.5], 1)
        self.free_pos = nn.Parameter(free)                       # learnable: neurons can move
        self.register_buffer("in_pos", face(-1.0, n_in))
        self.register_buffer("out_pos", face(1.0, n_out))
        self.log_sigma = nn.Parameter(torch.tensor(math.log(sigma)))
        # --- E: dense recurrent weights (masked/shaped by the distance kernel)
        with torch.no_grad():
            K = self.kernel()
            scale = g / math.sqrt((K ** 2).sum(1).mean().item())
        self.W = nn.Parameter(torch.randn(n, n, generator=gen) * scale)
        # --- B: per-neuron time constants (continuous-time dynamics)
        self.raw_tau = nn.Parameter(torch.randn(n, generator=gen) * 0.5)
        # --- D: per-neuron dampening of everything received, bounded in (0.8, 0.99)
        self.raw_gain = nn.Parameter(torch.zeros(n))
        self.bias = nn.Parameter(torch.zeros(n))
        self.win = nn.Parameter(torch.randn(n_in, generator=gen) * 3.0)
        self.out_scale = nn.Parameter(torch.tensor(4.0))
        # --- C: plasticity
        self.plastic = plastic
        self.lam = lam
        self.eta = nn.Parameter(torch.tensor(0.005 if plastic else 0.0), requires_grad=plastic)
        self.register_buffer("P", torch.zeros(n, n))              # slow persistent trace
        self.slow_learn = False
        self.slow_eta, self.slow_lam = 0.05, 0.9995

    # ------------------------------------------------------------------ geometry
    def pos(self):
        return torch.cat([self.in_pos, self.free_pos, self.out_pos], 0)

    def kernel(self):
        p = self.pos()
        d2 = (p[:, None, :] - p[None, :, :]).pow(2).sum(-1)
        return torch.exp(-d2 / (2 * self.log_sigma.exp() ** 2))

    def tau(self):
        return 2.0 + F.softplus(self.raw_tau) * 6.0

    def gain(self):
        return 0.8 + 0.19 * torch.sigmoid(self.raw_gain)

    # ------------------------------------------------------------------ dynamics
    def forward(self, u, H0=None):
        """u: (B,T) raw continuous signal.  Returns logits (B,n_out) read from the last
        window, plus final fast trace H."""
        B, T = u.shape
        n = self.n
        K = self.kernel()
        Wb = (self.W + (self.P if self.slow_learn or self.P.abs().sum() > 0 else 0)) * K
        tau, gain = self.tau(), self.gain()
        v = u.new_zeros(B, n)
        H = H0 if H0 is not None else (u.new_zeros(B, n, n) if self.plastic else None)
        win_full = F.pad(self.win, (0, n - self.n_in))
        acc = u.new_zeros(B, self.n_out)
        win_len = 25
        corr = None
        for t in range(T):
            r = torch.tanh(v)
            rec = r @ Wb.T
            if H is not None:
                rec = rec + torch.einsum("bij,bj->bi", H, r)
            I = u[:, t:t + 1] * win_full
            v = v + (-v + gain * (rec + I) + self.bias) / tau       # D: gain<1, B: leaky ODE
            if H is not None or self.slow_learn:
                r2 = torch.tanh(v)
            if H is not None:
                H = self.lam * H + self.eta * r2[:, :, None] * r[:, None, :] * K   # C: fast Hebbian
            if self.slow_learn:
                with torch.no_grad():
                    c = r2.T @ r / B
                    corr = c if corr is None else corr + c
            if t >= T - win_len:
                acc = acc + torch.tanh(v[:, -self.n_out:])
        if self.slow_learn:
            with torch.no_grad():
                self.P.mul_(self.slow_lam ** T).add_(self.slow_eta * corr / T * K)
        return self.out_scale * acc / win_len, H

    # ------------------------------------------------------------------ downtime
    @torch.no_grad()
    def consolidate(self, keep_frac=0.1, merge=False):
        """Downtime: keep the largest `keep_frac` of slow changes, delete the rest."""
        mag = self.P.abs().flatten()
        k = max(1, int(keep_frac * mag.numel()))
        theta = mag.kthvalue(mag.numel() - k + 1).values
        keep = self.P.abs() >= theta
        self.P.mul_(keep)
        if merge:                       # fold surviving changes into long-term weights
            self.W.add_(self.P)
            self.P.zero_()
        return keep.float().mean().item()
