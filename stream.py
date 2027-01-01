"""ALWAYS-RUNNING model (step 1 of the continuous design): one endless stream, no prompt/reply phases.

Every moment (10 ms) the network hears one cochlea frame and, through its 'mouth', either stays QUIET or says a letter.
What it says is fed back to it (it hears its own speech as an efference copy, held for S moments).  Nobody tells it when a
question starts or ends: training streams are several exchanges back to back with random pauses, and the target at every moment
is QUIET except at the moments where the right answer's letters should come out (a short pause after the question ends, then one letter
every S moments).  A listening head (CTC on the hearing face) is a training aid, as before.

  python stream.py train --init pilot/cai1_f.pt --minutes 120 --out pilot/st1.pt        (laptop: action "stream")
  python stream.py eval pilot/st1.pt                                                  (free-running on held-out-speed streams)
Live:  python live.py pilot/st1.pt"""
import argparse, os, random, time, difflib, sys as _sys0
if "--omp_spin" not in _sys0.argv:                                          # OpenMP worker threads (Intel OpenMP on Windows: KMP_BLOCKTIME 200 ms) spin at 100 % between the tiny CPU ops of every step and heat the laptop (shared cooler with the GPU): let them sleep
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE"); os.environ.setdefault("KMP_BLOCKTIME", "0")
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import re
from ca import CACore, NONE
from gpu_cap import apply_gpu_fraction

KINDS = []                       # question kinds (when --kind_w > 0)
QUIET = 256                      # mouth class 256 = stay quiet
GAP_SCALE = 1.0                  # scales the silent gap between exchanges (0.5 = half as much dead air)
SPLICE = None                    # spliced questions: dict(pool=[(question, reply)], bank={word: [trimmed mel renderings]}, p=share) - sentences built by joining recorded WORDS
EYES = None                      # picture questions: dict(items=[(mel, text, kind, arg)], p=share)  (frames then carry 768 extra columns: the 16x16x3 picture)
STRIDE = 1                       # sound frames merged per moment (2 = a moment is 20 ms; S and LATENCY are halved with it)
S, LATENCY = 4, 24               # moments per letter; moments between the end of a question and the first letter


class StreamCTM(nn.Module):
    """The same always-on job with the original sparse 3D CTM as the brain (starts from a CTM that already hears well)."""
    def __init__(self, n=512, n_in=48, n_fb=16, n_out=64, spont=0.0):
        super().__init__()
        from ctm import CTM
        self.net = CTM(n=n, k_local=16, plastic=False, n_in=n_in, n_fb=n_fb, n_out=n_out)
        self.mouth = nn.Linear(n_out, 257)
        self.spont, self.ckpt, self._wk = spont, False, None

    @property
    def silence(self): return self.net.silence
    def begin(self): self._wk = self.net.edge_weights()
    def zero_state(self, B, like): return like.new_zeros(B, self.net.n), like.new_zeros(B, 1)
    def step(self, v, H, mel_t, fb):
        v, H = self.net.step(v, H, mel_t, fb, *self._wk)
        if self.spont > 0: v = v + self.spont * (torch.rand_like(v) < 0.01).float() * torch.randn_like(v)
        return v, H
    def speak_logits(self, v): return self.mouth(torch.tanh(v[:, self.net.out_sl]))

    def _run(self, v, H, mels, fbs):
        outs, hears = [], []
        for t in range(mels.shape[1]):
            v, H = self.step(v, H, mels[:, t], fbs[:, t])
            outs.append(torch.tanh(v[:, self.net.out_sl])); hears.append(torch.tanh(v[:, self.net.free_sl]))
        return v, H, torch.stack(outs, 1), torch.stack(hears, 1)

    def forward(self, mel, fb, chunk=48):
        self.begin(); B, T, _ = mel.shape; v, H = self.zero_state(B, mel); O, Hs = [], []
        for s in range(0, T, chunk):
            if self.ckpt and self.training: v, H, o, hh = checkpoint(self._run, v, H, mel[:, s:s + chunk], fb[:, s:s + chunk], use_reentrant=False)
            else: v, H, o, hh = self._run(v, H, mel[:, s:s + chunk], fb[:, s:s + chunk])
            O.append(o); Hs.append(hh)
        return self.mouth(torch.cat(O, 1)), self.net.ctc_head(torch.cat(Hs, 1))


class StreamCA4(nn.Module):
    """4-D cellular automaton: cells on a W x G x G x G grid, each bonded to its 5x5x5x5 neighbourhood (625 cells), so any two cells are
    only a few steps apart.  One moment = one 4-D convolution (done as one 3-D convolution over the 5 neighbouring 3-D slices stacked).
    Ear = the 3-D face w=0, mouth = the face w=W-1, hearing aid reads the face x=0."""
    def __init__(self, G=6, W=6, C=8, n_mel=40, emb=16, spont=0.0):
        super().__init__()
        self.G, self.W, self.C, self.spont, self.ckpt = G, W, C, spont, False
        self.bond = nn.Conv3d(5 * C, C, 5, padding=2, bias=False)              # the shared 5x5x5x5 rule
        with torch.no_grad(): self.bond.weight.mul_(0.6 * (8 / C) ** 0.5 / 5 ** 0.5)
        self.gain = nn.Parameter(torch.ones(1, C, W, G, G, G)); self.bias = nn.Parameter(torch.zeros(1, C, W, G, G, G))
        self.raw_tau = nn.Parameter(torch.zeros(1, C, 1, 1, 1, 1))
        self.emb = nn.Embedding(258, emb)
        face = C * G * G * G
        self.ear = nn.Linear(n_mel + emb, face); self.mouth = nn.Linear(face, 257); self.hear_head = nn.Linear(C * W * G * G, 257)
        self.register_buffer("silence", torch.zeros(n_mel))

    def tau(self): return 1.5 + F.softplus(self.raw_tau) * 4
    def begin(self): pass
    def zero_state(self, B, like):
        x = like.new_zeros(B, self.C, self.W, self.G, self.G, self.G); return x, torch.zeros(1, device=like.device)

    def step(self, x, h, mel_t, fb):
        B, C, W, G = x.shape[0], self.C, self.W, self.G
        r = torch.tanh(x)
        rp = F.pad(r, (0, 0, 0, 0, 0, 0, 2, 2))                                # pad the 4th direction
        stack = torch.cat([rp[:, :, d:d + W] for d in range(5)], 1)          # (B, 5C, W, G, G, G): the 5 neighbouring slices
        stack = stack.permute(0, 2, 1, 3, 4, 5).reshape(B * W, 5 * C, G, G, G)
        rec = self.bond(stack).reshape(B, W, C, G, G, G).permute(0, 2, 1, 3, 4, 5) * self.gain
        inp = self.ear(torch.cat([mel_t, self.emb(fb)], -1)).view(B, C, 1, G, G, G)
        drive = rec + self.bias
        drive = torch.cat([drive[:, :, :1] + inp, drive[:, :, 1:]], 2)
        x = x + (-x + drive) / self.tau()
        if self.spont > 0: x = x + self.spont * (torch.rand_like(x) < 0.01).float() * torch.randn_like(x)
        return x, h

    def speak_logits(self, x): return self.mouth(torch.tanh(x[:, :, -1]).flatten(1))
    def _feats(self, x): return torch.tanh(x[:, :, -1]).flatten(1), torch.tanh(x[:, :, :, 0]).flatten(1)

    def _run(self, x, h, mels, fbs):
        outs, hears = [], []
        for t in range(mels.shape[1]):
            x, h = self.step(x, h, mels[:, t], fbs[:, t]); o, hh = self._feats(x); outs.append(o); hears.append(hh)
        return x, h, torch.stack(outs, 1), torch.stack(hears, 1)

    def forward(self, mel, fb, chunk=48):
        B, T, _ = mel.shape; x, h = self.zero_state(B, mel); O, Hs = [], []
        for s in range(0, T, chunk):
            if self.ckpt and self.training: x, h, o, hh = checkpoint(self._run, x, h, mel[:, s:s + chunk], fb[:, s:s + chunk], use_reentrant=False)
            else: x, h, o, hh = self._run(x, h, mel[:, s:s + chunk], fb[:, s:s + chunk])
            O.append(o); Hs.append(hh)
        return self.mouth(torch.cat(O, 1)), self.hear_head(torch.cat(Hs, 1))


class StreamCA2(nn.Module):
    """2-D cellular automaton: a G x G sheet of cells, each bonded to its 5x5 neighbourhood (one conv2d per moment).
    Ear = the left edge column, mouth = the right edge column, hearing aid reads the top row."""
    def __init__(self, G=42, C=8, n_mel=40, emb=16, spont=0.0):
        super().__init__()
        self.G, self.C, self.spont, self.ckpt = G, C, spont, False
        self.bond = nn.Conv2d(C, C, 5, padding=2, bias=False)
        with torch.no_grad(): self.bond.weight.mul_(0.6 * (8 / C) ** 0.5 * (125 / 25) ** 0.5)   # same total drive with 25 instead of 125 neighbours
        self.gain = nn.Parameter(torch.ones(1, C, G, G)); self.bias = nn.Parameter(torch.zeros(1, C, G, G))
        self.raw_tau = nn.Parameter(torch.zeros(1, C, 1, 1))
        self.emb = nn.Embedding(258, emb)
        self.ear = nn.Linear(n_mel + emb, C * G); self.mouth = nn.Linear(C * G, 257); self.hear_head = nn.Linear(C * G, 257)
        self.register_buffer("silence", torch.zeros(n_mel))

    def tau(self): return 1.5 + F.softplus(self.raw_tau) * 4
    def begin(self): pass
    def zero_state(self, B, like): return like.new_zeros(B, self.C, self.G, self.G), torch.zeros(1, device=like.device)

    def step(self, x, h, mel_t, fb):
        B = x.shape[0]
        rec = self.bond(torch.tanh(x)) * self.gain
        inp = self.ear(torch.cat([mel_t, self.emb(fb)], -1)).view(B, self.C, self.G, 1)
        drive = rec + self.bias
        drive = torch.cat([drive[:, :, :, :1] + inp, drive[:, :, :, 1:]], 3)
        x = x + (-x + drive) / self.tau()
        if self.spont > 0: x = x + self.spont * (torch.rand_like(x) < 0.01).float() * torch.randn_like(x)
        return x, h

    def speak_logits(self, x): return self.mouth(torch.tanh(x[:, :, :, -1]).flatten(1))

    def _run(self, x, h, mels, fbs):
        outs, hears = [], []
        for t in range(mels.shape[1]):
            x, h = self.step(x, h, mels[:, t], fbs[:, t])
            outs.append(torch.tanh(x[:, :, :, -1]).flatten(1)); hears.append(torch.tanh(x[:, :, 0, :]).flatten(1))
        return x, h, torch.stack(outs, 1), torch.stack(hears, 1)

    def forward(self, mel, fb, chunk=48):
        B, T, _ = mel.shape; x, h = self.zero_state(B, mel); O, Hs = [], []
        for s in range(0, T, chunk):
            if self.ckpt and self.training: x, h, o, hh = checkpoint(self._run, x, h, mel[:, s:s + chunk], fb[:, s:s + chunk], use_reentrant=False)
            else: x, h, o, hh = self._run(x, h, mel[:, s:s + chunk], fb[:, s:s + chunk])
            O.append(o); Hs.append(hh)
        return self.mouth(torch.cat(O, 1)), self.hear_head(torch.cat(Hs, 1))


def build(cfg):
    if cfg.get("core") == "pipe":
        import pipes; pipes.AXIS['on'] = bool(cfg.get('pipe_axis', 0)); pipes.NOISE.update(dict(zip(('mm', 'droop', 'state'), [float(v) for v in str(cfg.get('pipe_noise', '') or '0,0,0').split(',')])), on=bool(str(cfg.get('pipe_noise', '') or '').strip())); return pipes.StreamPipe(G=cfg["ca_g"], C=cfg["ca_c"], L=cfg["pipe_l"], k=cfg.get("ca_k", 3), place=cfg.get("pipe_place", 0), spont=cfg.get("spont", 0.0), chunk=cfg.get("pipe_chunk", 64), sep=cfg.get("pipe_sep", False), fast_scan=not cfg.get("pipe_dbl", False), scan_kind=cfg.get("pipe_scan", "log"), mouth=cfg.get("pipe_mouth", "face"), dw=cfg.get("pipe_dw", "conv"), rates=cfg.get("pipe_rates"), spatial_every=cfg.get("pipe_spatial", 1), n_aux=cfg.get("pipe_aux", 0), n_kind=cfg.get("pipe_kind", 0), eye_dim=cfg.get("pipe_eye", 0), motor=cfg.get("motor", 0), inner=cfg.get("pipe_inner", 0), listen=cfg.get("pipe_listen", 0), area=cfg.get("pipe_area", 0), predict=cfg.get("pipe_predict", 0), recall=cfg.get("pipe_recall", 0), episode=cfg.get("pipe_episode", 0), recency=cfg.get("pipe_recency", 0), topdown=cfg.get("pipe_topdown", 0), area_h=cfg.get("pipe_area_h", 384), area_l=cfg.get("pipe_area_l", 2), hear_at=cfg.get("pipe_hear_at"), n_ops=cfg.get("pipe_ops", 0), n_opsg=cfg.get("pipe_opsg", 0), talk=cfg.get("talk", 0), talk_att=cfg.get("talk_att", 0), talk_vq=cfg.get("talk_vq", 0))
    if cfg.get("core") == "two": return StreamTwoArea(G=cfg["ca_g"], C=cfg["ca_c"], Gh=cfg.get("ca_gh", 10), spont=cfg.get("spont", 0.0))
    if cfg.get("core") == "streami": return StreamCAInner(G=cfg["ca_g"], C=cfg["ca_c"], hex=cfg.get("ca_hex", False), spont=cfg.get("spont", 0.0))
    if cfg.get("core") == "stream2": return StreamCA2(G=cfg["ca_g"], C=cfg["ca_c"], spont=cfg.get("spont", 0.0))
    if cfg.get("core") == "stream4": return StreamCA4(G=cfg["ca_g"], W=cfg["ca_w"], C=cfg["ca_c"], spont=cfg.get("spont", 0.0))
    if cfg.get("core") == "stream_ctm": return StreamCTM(n=cfg["n"], n_in=cfg["n_in"], n_fb=cfg["n_fb"], n_out=cfg["n_out"], spont=cfg.get("spont", 0.0))
    return StreamCA(G=cfg["ca_g"], C=cfg["ca_c"], hex=cfg.get("ca_hex", False), spont=cfg.get("spont", 0.0), k=cfg.get("ca_k", 5), sep=cfg.get("ca_sep", False), fast=cfg.get("ca_fast", True), persist=cfg.get("ca_persist", False))


class StreamCA(CACore):
    def __init__(self, G=12, C=8, hex=False, spont=0.0, k=5, sep=False, fast=True, persist=False):
        super().__init__(G=G, C=C, plastic=False, hex=hex, k=k, sep=sep)
        self.persist = persist                                             # the 'physical' version: one persistent GPU kernel per stream (ca_persistent.py), G=12 C=12 k=5 only
        self.fast = fast                                                   # fused time loop (same maths, ~4x fewer GPU kernel launches per moment)
        self.mouth = nn.Linear(C * G * G, 257)                             # 256 letters + QUIET
        self.hear_head = nn.Linear(C * G * G, 257)                         # 256 letters + CTC blank (training aid)
        self.spont = spont                                                 # spontaneous firing: random kicks to random cells (step 2)

    def step(self, x, h, mel_t, fb):
        if not self.fast:
            x, h = super().step(x, h, mel_t, fb)
            if self.spont > 0: x = x + self.spont * (torch.rand_like(x) < 0.01).float() * torch.randn_like(x)
            return x, h
        inp = self.ear(torch.cat([mel_t, self.emb(fb)], -1)).view(-1, self.C, self.G, self.G)
        conv = F.conv3d(torch.tanh(x), self.bond.weight * self.bond_mask, padding=self.k // 2, groups=(self.C if self.sep else 1))
        if self.sep: conv = self.mix(conv)
        drive = torch.addcmul(self.bias, conv.to(self.bias.dtype), self.gain)       # bias + conv * gain   (h is always 0 in the stream CA)
        drive[:, :, 0] += inp                                              # the ear sits on face z=0
        x = torch.lerp(x, drive, 1.0 / self.tau())                         # x + (drive - x) / tau
        if self.spont > 0: x = x + self.spont * (torch.rand_like(x) < 0.01).float() * torch.randn_like(x)
        return x, h

    def begin(self): pass
    def zero_state(self, B, like):
        x = like.new_zeros(B, self.C, self.G, self.G, self.G); return x, torch.zeros_like(x)
    def speak_logits(self, x): return self.mouth(torch.tanh(x[:, :, -1]).flatten(1))

    def _run(self, x, h, mels, fbs):
        if not (self.fast and type(self).step is StreamCA.step): return self._run_slow(x, h, mels, fbs)        # subclasses with their own step keep the plain loop
        B, Tc = mels.shape[:2]
        inp = self.ear(torch.cat([mels, self.emb(fbs)], -1)).view(B, Tc, self.C, self.G, self.G)      # every ear input of the chunk in ONE matrix multiply
        wk = self.bond.weight * self.bond_mask; inv_tau = 1.0 / self.tau(); pad = self.k // 2; grp = self.C if self.sep else 1
        noise = None
        if self.spont > 0:                                                  # all the spontaneous kicks of the chunk drawn at once
            noise = self.spont * (torch.rand(B, Tc, *x.shape[1:], device=x.device) < 0.01).to(x.dtype) * torch.randn(B, Tc, *x.shape[1:], device=x.device, dtype=x.dtype)
        outs, hears = [], []
        for t in range(Tc):
            conv = F.conv3d(torch.tanh(x), wk, padding=pad, groups=grp)
            if self.sep: conv = self.mix(conv)
            drive = torch.addcmul(self.bias, conv.to(self.bias.dtype), self.gain)
            drive[:, :, 0] += inp[:, t]
            x = torch.lerp(x, drive, inv_tau)
            if noise is not None: x = x + noise[:, t]
            outs.append(torch.tanh(x[:, :, -1]).flatten(1)); hears.append(torch.tanh(x[:, :, :, 0]).flatten(1))
        return x, h, torch.stack(outs, 1), torch.stack(hears, 1)

    def _run_slow(self, x, h, mels, fbs):
        outs, hears = [], []
        for t in range(mels.shape[1]):
            x, h = self.step(x, h, mels[:, t], fbs[:, t])
            outs.append(torch.tanh(x[:, :, -1]).flatten(1)); hears.append(torch.tanh(x[:, :, :, 0]).flatten(1))
        return x, h, torch.stack(outs, 1), torch.stack(hears, 1)

    def forward(self, mel, fb, chunk=48):
        B, T, _ = mel.shape
        if self.persist and self.k == 5 and not self.sep and self.G == 12 and self.C == 12 and type(self) is StreamCA:
            from ca_persistent import ca_persistent_run
            inp = self.ear(torch.cat([mel, self.emb(fb)], -1)).view(B, T, self.C, self.G, self.G)
            om, oh = ca_persistent_run(inp, self.bond.weight * self.bond_mask, self.gain, self.bias, (1.0 / self.tau()).flatten(), self.spont, backend=("cuda" if mel.is_cuda else "torch"))
            return self.mouth(om), self.hear_head(oh)
        x, h = self.zero_state(B, mel); O, Hs = [], []
        for s in range(0, T, chunk):
            if self.ckpt and self.training: x, h, o, hh = checkpoint(self._run, x, h, mel[:, s:s + chunk], fb[:, s:s + chunk], use_reentrant=False)
            else: x, h, o, hh = self._run(x, h, mel[:, s:s + chunk], fb[:, s:s + chunk])
            O.append(o); Hs.append(hh)
        return self.mouth(torch.cat(O, 1)), self.hear_head(torch.cat(Hs, 1))


class StreamCAInner(StreamCA):
    """Always-on CA with a continuous INNER VOICE: every moment its hearing head says (silently) the letter it thinks it is hearing, and that letter is
    fed straight back into it (a second efference copy).  So what it hears is turned into clean letters inside it - like the read-back that made the
    prompt-driven model robust - but continuously, with no phases.  The state's second slot carries the last inner letter."""
    def __init__(self, G=12, C=8, hex=False, spont=0.0, emb=16):
        super().__init__(G=G, C=C, hex=hex, spont=spont)
        self.inner_emb = nn.Embedding(258, emb)
        self.ear = nn.Linear(40 + 16 + emb, C * G * G)

    def zero_state(self, B, like):
        x = like.new_zeros(B, self.C, self.G, self.G, self.G); return x, torch.full((B,), NONE, dtype=torch.long, device=like.device)

    def step(self, x, tok, mel_t, fb):
        inp = self.ear(torch.cat([mel_t, self.emb(fb), self.inner_emb(tok)], -1)).view(-1, self.C, self.G, self.G)
        r = torch.tanh(x)
        rec = self.neigh(r) * self.gain
        drive = rec + self.bias
        drive = torch.cat([drive[:, :, :1] + inp[:, :, None], drive[:, :, 1:]], 2)
        x = x + (-x + drive) / self.tau()
        if self.spont > 0: x = x + self.spont * (torch.rand_like(x) < 0.01).float() * torch.randn_like(x)
        with torch.no_grad():
            c = self.hear_head(torch.tanh(x[:, :, :, 0]).flatten(1)).argmax(1)
            tok = torch.where(c == 256, torch.full_like(c, NONE), c)              # CTC blank = nothing new heard -> no inner letter
        return x, tok


class StreamTwoArea(nn.Module):
    """Two brain areas, both cellular automata, running together every moment:
       HEARING area  - gets the sound; its hearing head turns it into letters (trained with CTC), like auditory cortex.
       LANGUAGE area - never sees raw sound: it gets the letters the hearing area hears (one per moment, or nothing) and its own speech,
                       and does the talking (mouth).  Every rendering of a sentence reaches it as (nearly) the same letters, so answers do not
                       depend on how the sentence happened to be said."""
    def __init__(self, G=12, C=8, Gh=10, spont=0.0, emb=16):
        super().__init__()
        self.hear = StreamCA(G=Gh, C=C, spont=spont)                       # its mouth is unused; hear_head is the output
        self.lang = StreamCA(G=G, C=C, spont=spont)
        self.lang.ear = nn.Linear(2 * emb, C * G * G); self.tok_emb = nn.Embedding(258, emb)
        self.ckpt, self.spont = False, spont
        self.register_buffer("silence", torch.zeros(40))
        self.C, self.G = C, G

    def begin(self): pass
    def zero_state(self, B, like):
        xh, _ = self.hear.zero_state(B, like); xl, _ = self.lang.zero_state(B, like)
        return (xh, xl), torch.full((B,), NONE, dtype=torch.long, device=like.device)

    def step(self, X, tok, mel_t, fb):
        xh, xl = X
        xh, _ = self.hear.step(xh, 0.0, mel_t, torch.full_like(fb, NONE))
        with torch.no_grad():
            c = self.hear.hear_head(torch.tanh(xh[:, :, :, 0]).flatten(1)).argmax(1)
            tok = torch.where(c == 256, torch.full_like(c, NONE), c)
        L = self.lang
        inp = L.ear(torch.cat([self.tok_emb(tok), L.emb(fb)], -1)).view(-1, L.C, L.G, L.G)
        r = torch.tanh(xl); rec = L.neigh(r) * L.gain
        drive = rec + L.bias; drive = torch.cat([drive[:, :, :1] + inp[:, :, None], drive[:, :, 1:]], 2)
        xl = xl + (-xl + drive) / L.tau()
        if self.spont > 0: xl = xl + self.spont * (torch.rand_like(xl) < 0.01).float() * torch.randn_like(xl)
        return (xh, xl), tok

    def speak_logits(self, X): return self.lang.mouth(torch.tanh(X[1][:, :, -1]).flatten(1))

    def _run(self, xh, xl, tok, mels, fbs):
        outs, hears = [], []
        for t in range(mels.shape[1]):
            (xh, xl), tok = self.step((xh, xl), tok, mels[:, t], fbs[:, t])
            outs.append(torch.tanh(xl[:, :, -1]).flatten(1)); hears.append(torch.tanh(xh[:, :, :, 0]).flatten(1))
        return xh, xl, tok, torch.stack(outs, 1), torch.stack(hears, 1)

    def forward(self, mel, fb, chunk=48):
        B, T, _ = mel.shape; (xh, xl), tok = self.zero_state(B, mel); O, Hs = [], []
        for s in range(0, T, chunk):
            if self.ckpt and self.training: xh, xl, tok, o, hh = checkpoint(self._run, xh, xl, tok, mel[:, s:s + chunk], fb[:, s:s + chunk], use_reentrant=False)
            else: xh, xl, tok, o, hh = self._run(xh, xl, tok, mel[:, s:s + chunk], fb[:, s:s + chunk])
            O.append(o); Hs.append(hh)
        return self.lang.mouth(torch.cat(O, 1)), self.hear.hear_head(torch.cat(Hs, 1))


def splice_item(rng, sil):
    """a question built by splicing recorded words (random rendering, trimmed, sped up, tiny gaps) following a grammar frame from the pool -> (mel, reply, say); None if a word is missing"""
    _, q, reply = rng.choice(SPLICE["pool"]); toks = re.findall(r"[a-z']+", q.lower()); bank = SPLICE["bank"]
    if not toks or any(w not in bank for w in toks): return None
    segs = []
    for i, w in enumerate(toks):
        seg = rng.choice(bank[w]); f = rng.uniform(0.55, 0.85)
        segs.append(F.interpolate(seg.T[None], size=max(4, round(len(seg) * f)), mode="linear", align_corners=False)[0].T)
        if i < len(toks) - 1: g = rng.randint(1, 3); segs.append(sil.expand(g, -1) + 0.1 * torch.randn(g, sil.shape[-1]))
    mel = torch.cat(segs)
    if STRIDE > 1: mel = F.avg_pool1d(mel.T[None], STRIDE, STRIDE, ceil_mode=True)[0].T
    return mel, reply, re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", q.lower())).strip()


ECHO = None                      # WORD SCHOOL: "say <words>" -> the words.  dict(bank={word: [train renderings]}, test={word: [held-out rendering]}, p, n)


def trim_bank(path, st, sil0, tags):
    """isolated word recordings -> {word: [trimmed mel renderings]} (silence cut off both ends), only the renderings with these tags"""
    wb = torch.load(path); bank = {}
    for m_, me in zip(wb["mels"], wb["meta"]):
        if me["tag"] not in tags: continue
        mel_w = (m_.float() - st["mean"]) / st["std"]; e = (mel_w - sil0).abs().mean(1); thr = e.min() + 0.3 * (e.max() - e.min()); idx = (e > thr).nonzero().flatten()
        if len(idx) >= 3: bank.setdefault(me["prompt"], []).append(mel_w[max(0, int(idx[0]) - 1): int(idx[-1]) + 2])
    return bank


def join_words(rng, sil, bank, toks):
    """recorded words (random rendering, sped up, tiny gaps) -> one utterance"""
    segs = []
    for i, w in enumerate(toks):
        seg = rng.choice(bank[w]); f = rng.uniform(0.55, 0.85)
        segs.append(F.interpolate(seg.T[None], size=max(4, round(len(seg) * f)), mode="linear", align_corners=False)[0].T)
        if i < len(toks) - 1: g = rng.randint(1, 3); segs.append(sil.expand(g, -1) + 0.1 * torch.randn(g, sil.shape[-1]))
    mel = torch.cat(segs)
    if STRIDE > 1: mel = F.avg_pool1d(mel.T[None], STRIDE, STRIDE, ceil_mode=True)[0].T
    return mel


def natural_bank(path, st, tags, stride):
    """whole phrases "say <word>" spoken naturally by Piper -> {word: [mel renderings]} (these tags only), fed exactly like ordinary questions"""
    d = torch.load(path); bank = {}
    for m_, me in zip(d["mels"], d["meta"]):
        if me["tag"] not in tags: continue
        x = (m_.float() - st["mean"]) / st["std"]
        if stride > 1: x = F.avg_pool1d(x.T[None], stride, stride, ceil_mode=True)[0].T
        bank.setdefault(me["reply"], []).append(x)
    return bank


def natural_testset(n=120, seed=321):
    r = random.Random(seed); ws = [w for w in ECHO["words"] if w in ECHO["nat_test"]]
    return [(ECHO["nat_test"][w][0], w, "say " + w) for w in (ws[r.randint(0, len(ws) - 1)] for _ in range(n))]


def echo_item(rng, sil, bank, nmax, n=None):
    """the word-school exercise: hear "say" and 1..nmax words, then say the words back -> (mel, reply, say)"""
    if n is None: u = rng.random(); n = 1 if (nmax < 2 or u < 0.55) else (2 if (nmax < 3 or u < 0.85) else 3)
    words = ECHO["words"]; pick = [words[rng.randint(0, len(words) - 1)] for _ in range(n)]
    if n == 1 and bank is ECHO["bank"] and ECHO.get("nat") and pick[0] in ECHO["nat"] and rng.random() < ECHO["nat_p"]:       # (training only) the naturally spoken phrase
        return rng.choice(ECHO["nat"][pick[0]]), pick[0], "say " + pick[0]
    return join_words(rng, sil, bank, ["say"] + pick), " ".join(pick), "say " + " ".join(pick)


def echo_testset(sil, n1=120, n2=60, seed=123):
    """held-out renderings (never trained on): single words and word pairs, the same list every time"""
    r = random.Random(seed); torch.manual_seed(seed)
    return [echo_item(r, sil, ECHO["test"], 1, n=1) for _ in range(n1)] + [echo_item(r, sil, ECHO["test"], 2, n=2) for _ in range(n2)]


PICK = None                      # PICKING a word out of a whole sentence: "last <sentence>" / "number <sentence>" -> that word.  dict(cue={word: [train]}, test={word: [held out]}, p)
NUMWORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def pick_item(rng, sil, item, cue_bank, task=None):
    """a spoken cue word, a short gap, then a naturally spoken sentence; the reply is its last word, or the first number in it -> (mel, reply, say), or None"""
    mel, _, say = item; words = say.split(); nums = [w for w in words if w in NUMWORDS]
    if not words: return None
    if task is None: task = "number" if (nums and rng.random() < 0.6) else "last"
    if task == "number" and not nums: return None
    cue = join_words(rng, sil, cue_bank, [task]); g = rng.randint(2, 5)
    return torch.cat([cue, sil.expand(g, -1) + 0.1 * torch.randn(g, sil.shape[-1]), mel]), (nums[0] if task == "number" else words[-1]), task + " " + say


def pick_testset(sil, test_items, task, seed=77):
    """the picking exercise on UNSEEN sentences with a held-out rendering of the cue"""
    r = random.Random(seed); torch.manual_seed(seed)
    return [x for x in (pick_item(r, sil, it, PICK["test"], task) for it in test_items) if x is not None]


def grow_pipes(sd, own, G):
    """GROW a trained pipes brain to more channels without changing what it does: old weights are copied into the bigger tensors, and every connection FROM a new
    channel into an old one (or into the mouth / hearing / classifier read-outs) starts at zero, so at first the grown brain behaves exactly like the old one."""
    L0 = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("layers."))
    C0, C1 = sd["layers.0.cell"].shape[1], own["layers.0.cell"].shape[1]; assert C1 >= C0, "grow: the new brain must not have fewer channels"
    out = {}; n0 = C0 * G * G
    for k, w in own.items():
        if k not in sd:
            if k.startswith("layers.") and int(k.split(".")[1]) >= L0:          # an EXTRA layer on top: starts as an identity (no inflow, nothing held), then learns
                v = w.clone()
                if k.endswith("pipes.1.weight") or k.endswith(".cell"): v.zero_()
                elif k.endswith("pipes.1.bias"): v[:C1].zero_()
                out[k] = v
            continue
        o = sd[k]; v = w.clone()
        if o.shape == w.shape: v = o.clone()
        elif k.startswith("ear."): v[:n0] = o
        elif k.split(".")[0] in ("mouth", "hear_head", "kind", "aux", "motor_in") and k.endswith("weight"):
            if o.shape[0] != w.shape[0]: continue                                  # a different answer list: that training aid starts afresh
            v.zero_(); v[:, :n0] = o
        elif k.endswith(".cell"): v[:, :C0] = o
        elif k.endswith("pipes.0.weight") or k.endswith("pipes.0.bias"):
            if o.shape[0] == C0: v[:C0] = o
            else: raise ValueError(f"grow: unexpected {k} {tuple(o.shape)} (only separable pipes can be grown)")
        elif k.endswith("pipes.1.weight"):
            for a0, a1 in ((0, 0), (C0, C1)):                                      # first half = what flows in, second half = how far the valves open
                v[a1:a1 + C0] = 0; v[a1:a1 + C0, :C0] = o[a0:a0 + C0]
        elif k.endswith("pipes.1.bias"): v[:C0] = o[:C0]; v[C1:C1 + C0] = o[C0:]
        elif k in ("hear_area.pin.weight", "ops.weight") and o.shape[0] == w.shape[0] and o.shape[1] == n0: v.zero_(); v[:, :n0] = o      # read the grid's hearing face / top (channel-major, old channels first): the new channels start unread
        elif k == "listen.val_in.weight" and o.shape[0] == w.shape[0] and w.shape[1] - o.shape[1] == (C1 - C0) * G * G: v.zero_(); v[:, :n0] = o[:, :n0]; v[:, n0 + (C1 - C0) * G * G:] = o[:, n0:]      # [heard | sound features | mel]: the heard part widens, the rest shifts right
        else: continue
        out[k] = v
    return out


def grow_grid(sd, own, G0, G1):
    """GROW a trained pipes brain to a BIGGER GRID (G0^3 -> G1^3 cells): the old cells keep their place in the corner (z, y, x = 0..G0-1; the ear face z=0 and the hearing face y=0 stay where they were),
    the new shell starts untuned (cell tuning 0, no ear input, no read-out weight).  The read-outs average over depth, so their weights are scaled by G1/G0 to keep the old signal's size.
    All pipe / valve weights are shared by every cell, so they carry over unchanged.  Not exactly the old function (old border cells now have neighbours), but close; training does the rest."""
    out = {}; sc = G1 / G0
    for k, w in own.items():
        if k not in sd: continue
        o = sd[k]
        if o.shape == w.shape: out[k] = o.clone(); continue
        v = torch.zeros_like(w)
        if k.endswith(".cell") and o.dim() == 5: v[:, :, :G0, :G0, :G0] = o
        elif o.dim() == 2 and o.shape[1] != w.shape[1] and o.shape[1] % (G0 * G0) == 0 and w.shape[1] % (G1 * G1) == 0:              # a read-out / the ear: (..., C*G*G)
            if o.shape[0] != w.shape[0]: continue                                              # a different answer list (aux head): starts afresh as in every other job
            C_ = o.shape[1] // (G0 * G0); a_ = o.reshape(o.shape[0], C_, G0, G0); b_ = v.reshape(v.shape[0], C_, G1, G1); b_[:, :, :G0, :G0] = a_ * (1.0 if k.startswith("ear") else sc)
        elif o.dim() == 2 and o.shape[0] != w.shape[0] and o.shape[0] % (G0 * G0) == 0 and w.shape[0] % (G1 * G1) == 0:              # ear.weight: (C*G*G, inputs)
            C_ = o.shape[0] // (G0 * G0); a_ = o.reshape(C_, G0, G0, o.shape[1]); b_ = v.reshape(C_, G1, G1, o.shape[1]); b_[:, :G0, :G0] = a_
        elif o.dim() == 1 and o.shape[0] % (G0 * G0) == 0 and w.shape[0] % (G1 * G1) == 0 and k.startswith("ear"):                      # ear.bias
            C_ = o.shape[0] // (G0 * G0); v.reshape(C_, G1, G1)[:, :G0, :G0] = o.reshape(C_, G0, G0)
        else: continue
        out[k] = v
    return out


def grow_motor(sd, own, H0, H1, std=0.02):
    """WIDEN the speech area (GRU) from H0 to H1 units without changing what it does: old units keep their weights and never read the new ones, the new units read the old state and the input with small random weights
    (so they carry signal and can learn) but write NOTHING yet (zero output weights) - exactly the old function at the start, and the new units get gradients from the first step."""
    out = {}; g = torch.Generator().manual_seed(7)
    for k, w in own.items():
        if k not in sd: continue
        o = sd[k]
        if o.shape == w.shape: out[k] = o.clone(); continue
        v = torch.zeros_like(w)
        if k.startswith("motor.") and o.dim() >= 1 and o.shape[0] == 3 * H0 and w.shape[0] == 3 * H1:
            for gate in range(3):
                ro, rn = slice(gate * H0, (gate + 1) * H0), slice(gate * H1, gate * H1 + H0); rnew = slice(gate * H1 + H0, (gate + 1) * H1)
                if o.dim() == 2:
                    v[rn, :o.shape[1]] = o[ro]                                            # old units: their old weights (inputs, and old hidden state)
                    v[rnew, :] = torch.randn(H1 - H0, w.shape[1], generator=g) * std                   # new units: small random weights from input / old / new state
                    if k.startswith("motor.weight_hh"): v[rn, H0:] = 0.0                  # old units do NOT read the new units
                else: v[rn] = o[ro]                                                           # biases: new units 0
        elif k.startswith(("motor_out.weight", "ops_g.weight")) and o.dim() == 2 and o.shape[1] == H0 and w.shape[1] == H1: v[:, :H0] = o                  # read-outs: new units write nothing yet
        elif k.startswith("listen.") and o.dim() == 2 and o.shape[0] == w.shape[0] and w.shape[1] - o.shape[1] == H1 - H0: v[:, :o.shape[1]] = o      # the listening memory READS the speech state (its look queries, steer, gate): old columns kept, the new units' columns start at zero = the same look as before
        else: continue
        out[k] = v
    return out


# ---------------------------------------------------------------- evolvable TRAINING RECIPES (a small python file the genetic algorithm / a local LLM rewrites)
RECIPE = None
RECIPE_KEYS = dict(first_w=(0, 30), reply_quiet=(0.2, 30), aux_w=(0, 5), kind_w=(0, 5), ctc_w=(0, 3), surprise_w=(0, 3), fb_noise=(0, 0.4), spont=(0, 0.3), lr=(1e-4, 4e-3),
                   quiet_w=(0.02, 1.0), ema=(0, 0.9995), splice_p=(0, 0.8), eyes_p=(0, 0.8), rl_w=(0, 2.0), echo_p=(0, 0.9))
_SAFE = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n) for n in
         ("abs", "min", "max", "sum", "len", "range", "float", "int", "bool", "list", "tuple", "dict", "set", "enumerate", "zip", "round", "sorted", "reversed", "any", "all", "isinstance", "print", "pow", "divmod", "map", "filter", "slice", "str", "ValueError", "Exception", "TypeError", "IndexError", "KeyError", "StopIteration", "True", "False", "None")}


def load_recipe(path):
    """A recipe is a python file: PARAMS = {...} (numeric settings), and optional hooks  lr_mult(frac) / token_weights(TG, wins, S, LATENCY, QUIET) / augment(M, FB, TG, wins).
    It is checked (only torch/math/random imports, no file/system/eval access) and run with a restricted set of builtins."""
    import ast, math as _m
    src = open(path, encoding="utf-8").read(); tree = ast.parse(src)
    banned = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "getattr", "setattr", "delattr", "vars", "breakpoint", "exit", "quit", "os", "sys", "subprocess", "shutil", "socket"}
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Import):
            for al in nd.names:
                if al.name.split(".")[0] not in ("torch", "math", "random"): raise ValueError(f"recipe: import {al.name} not allowed")
        elif isinstance(nd, ast.ImportFrom):
            if (nd.module or "").split(".")[0] not in ("torch", "math", "random"): raise ValueError(f"recipe: import from {nd.module} not allowed")
        elif isinstance(nd, ast.Name) and nd.id in banned: raise ValueError(f"recipe: name {nd.id} not allowed")
        elif isinstance(nd, ast.Attribute) and (nd.attr.startswith("__") or nd.attr in ("system", "popen", "remove", "rmdir", "unlink", "save", "load", "write_text", "read_text")): raise ValueError(f"recipe: attribute {nd.attr} not allowed")
    ns = {"torch": torch, "math": _m, "random": random, "__builtins__": dict(_SAFE, __import__=__import__)}
    exec(compile(tree, path, "exec"), ns)
    return ns


class _Seq:                                  # a 'rng' that hands make_stream the exchanges in a fixed order (for judging a checkpoint on the same questions every time)
    def __init__(self, seq, seed): self.seq, self.r = list(seq), random.Random(seed)
    def choice(self, items): return self.seq.pop(0)
    def randint(self, a, b): return self.r.randint(a, b)
    def uniform(self, a, b): return self.r.uniform(a, b)
    def gauss(self, a, b): return self.r.gauss(a, b)
    def random(self): return self.r.random()


EACHD = []       # (prompt text, right reply, what it said) per answer of the last fitness_eval
EACH = []        # (cluster, 0/1) per answer of the last fitness_eval, for paired errors in evalout/score_chat.py


def own_letters(FB, TG, said, share, S):
    """For a random `share` of the letters it should say, the echo it hears becomes the letter IT chose at the moment that letter was due
    (timetable unchanged: moments 1..S after the letter starts).  Where it chose to stay quiet the correct letter is kept."""
    on = (TG >= 0) & (TG != QUIET); on[:, 1:] &= TG[:, :-1] == QUIET
    on &= (said != QUIET) & (torch.rand(TG.shape, device=TG.device) < share)
    out = FB.clone()
    for k in range(1, S + 1): out[:, k:] = torch.where(on[:, :-k] & (FB[:, k:] != NONE), said[:, :-k].to(FB.dtype), out[:, k:])
    return out


@torch.no_grad()
def fitness_eval(m, items, sil, dev, reps=2, group=3, skip=()):
    """exact / letter-match of FREE-running answers to ALL the unseen phrasings (this is what the genetic algorithm maximises).  Every stream is stepped TOGETHER (one batch), seeded noise."""
    m.eval(); ss = []
    for rep in range(reps):
        for i in range(0, len(items), group):
            grp = items[i:i + group]; ss.append(make_stream(items, sil[0].cpu()[None], len(grp), _Seq(grp, i + 1000 * rep), splice=False, eyes=(dict(items=[], p=0.0) if EYES else None)))
    B = len(ss); T = max(len(x[0]) for x in ss); w0 = ss[0][0].shape[1]
    padm = lambda n: torch.cat([sil[0].cpu()[None].expand(n, -1), torch.zeros(n, w0 - sil.shape[1])], 1) if w0 > sil.shape[1] else sil[0].cpu()[None].expand(n, -1)
    M = torch.stack([torch.cat([x[0], padm(T - len(x[0]))]) for x in ss]).to(dev); torch.manual_seed(1000)
    said = [[] for _ in range(B)]; fb_c = [NONE] * B; fb_left = [0] * B; prev = [QUIET] * B; x, h = m.zero_state(B, M)
    for t in range(T):
        fbv = torch.tensor([fb_c[b] if fb_left[b] > 0 else NONE for b in range(B)], device=dev); fb_left = [v - 1 for v in fb_left]
        x, h = m.step(x, h, M[:, t], fbv)
        for b, c in enumerate(m.speak_logits(x).argmax(1).tolist()):
            if c != QUIET and c != prev[b]: said[b].append((t, chr(c))); fb_c[b], fb_left[b] = c, S
            prev[b] = c
    ex = tot = 0; sims = []; CHAIN[:] = [0, 0, 0]; EACH.clear(); EACHD.clear(); ng_ = (len(items) + group - 1) // group
    for b in range(B):
        for (p0, pend, rend, reply, say) in ss[b][3]:
            if reply in skip: continue
            ex0_ = ex
            got = "".join(c for t_, c in said[b] if pend <= t_ < rend); tot += 1; sims.append(difflib.SequenceMatcher(None, got, reply).ratio())
            if COT_MAP and _is_chain(reply):
                fin = got.split()[-1:] == reply.split()[-1:]; ex += fin; CHAIN[0] += 1; CHAIN[1] += fin; CHAIN[2] += got == reply
            elif COT_MAP and reply.split()[-1:] in (["yes"], ["no"]) and len(reply.split()) > 1: ex += got.split()[-1:] == reply.split()[-1:]   # looked-up fact, then yes/no: the verdict counts
            else: ex += got == reply
            EACH.append((b % ng_, float(ex - ex0_)))
            EACHD.append((say, reply, got))
    m.train(); return ex / max(tot, 1), sum(sims) / max(len(sims), 1)



def make_stream(items, sil, k=3, rng=random, stretch=0.0, eyes=None, splice=True):
    """k exchanges back to back.  Returns mel (T,40), fb (T,), target (T,), and the exchange windows (start, prompt_end, reply_end, reply, say)."""
    mels, fbs, tgts, wins = [], [], [], []
    t = 0; ey = eyes if eyes is not None else EYES; blank = torch.zeros(1, 768)
    wide = (lambda seg, im: torch.cat([seg, (blank if im is None else im).expand(len(seg), -1)], 1)) if ey else (lambda seg, im: seg)
    forced = []
    if splice and RECALL is not None and rng.random() < RECALL["p"]:       # told something ... (sometimes other talk) ... asked about it
        told_, asked_ = rng.choice(RECALL["pairs"])
        other_ = None
        older_ = None
        if RECALL.get("update") and rng.random() < RECALL["update"]:        # --recall_update: the SAME thing was said before with another value; the newer one is right
            for _try in range(60):
                t2_, a2_ = rng.choice(RECALL["pairs"])
                if a2_[2] == asked_[2] and a2_[1] != asked_[1]: older_ = t2_; break
        if older_ is None and RECALL.get("multi") and rng.random() < RECALL["multi"]:          # --recall_multi: TWO facts are told before the question (one of them is asked about)
            for _try in range(20):
                t2_, a2_ = rng.choice(RECALL["pairs"])
                if a2_[2] != asked_[2] and t2_[2] != told_[2]: other_ = t2_; break
        if older_ is not None:
            forced = [older_, told_, asked_]
            if RECALL.get("mix") and rng.random() < RECALL["mix"]:        # --recall_update_mix: another thing is mentioned too, so the answer is not simply the newest sentence
                for _try in range(20):
                    t2_, a2_ = rng.choice(RECALL["pairs"])
                    if a2_[2] != asked_[2] and t2_[2] != told_[2]: forced.insert(rng.choice((1, 2)), t2_); break
        elif other_ is not None: forced = ([told_, other_] if rng.random() < RECALL.get("first", 0.5) else [other_, told_]) + [asked_]
        else: forced = [told_] + ([rng.choice(items)] if rng.random() < 0.3 else []) + [asked_]
        k = max(k, len(forced))
    for _ in range(k):
        img = None
        if forced: mel, reply, say = forced.pop(0)
        elif ey and rng.random() < ey["p"]:                                  # a picture question: draw a scene, the answer is a fixed function of scene + question
            import eyes_world as EW
            mel, qtext, kind, arg = rng.choice(ey["items"])
            for _try in range(30):
                sc = EW.make_scene(rng); reply = EW.answer(sc, kind, arg)
                if reply is not None: break
            say = qtext; img = torch.from_numpy(sc["img"]).reshape(1, -1)
        elif splice and PICK is not None and PICK["p"] > 0 and rng.random() < PICK["p"] and (pk_ := pick_item(rng, sil[0] if sil.dim() > 1 else sil, rng.choice(items), PICK["cue"])) is not None: mel, reply, say = pk_
        elif splice and ECHO is not None and ECHO["p"] > 0 and rng.random() < ECHO["p"]: mel, reply, say = echo_item(rng, sil[0] if sil.dim() > 1 else sil, ECHO["bank"], ECHO["n"])
        elif splice and SPLICE is not None and rng.random() < SPLICE["p"] and (sp_ := splice_item(rng, sil)) is not None: mel, reply, say = sp_
        else: mel, reply, say = rng.choice(items)
        if stretch > 0:                                                    # speaking-speed variety (so a faster or slower voice is still understood)
            f = rng.uniform(1 - stretch, 1 + stretch)
            mel = F.interpolate(mel.T[None], size=max(8, round(len(mel) * f)), mode="linear", align_corners=False)[0].T
            mel = mel * rng.uniform(0.9, 1.1) + rng.gauss(0, 0.1)
        gap = rng.randint(max(2, int(20 * GAP_SCALE) // STRIDE), max(4, int(90 * GAP_SCALE) // STRIDE))
        mels.append(wide(sil.expand(gap, -1) + 0.3 * torch.randn(gap, sil.shape[-1]), None)); fbs.append(torch.full((gap,), NONE)); tgts.append(torch.full((gap,), QUIET)); t += gap
        p0 = t; mels.append(wide(mel, img)); fbs.append(torch.full((len(mel),), NONE)); tgts.append(torch.full((len(mel),), QUIET)); t += len(mel)
        pend = t
        fb_reply = reply
        if CORRUPT_P > 0 and CHAIN_POOL and rng is random and rng.random() < CORRUPT_P and (sp_ := _split_chain(reply)) is not None and CHAIN_POOL.get(len(sp_[0])):
            c_pre, c_rest = rng.choice(CHAIN_POOL[len(sp_[0])]); fb_reply = c_pre + " " + c_rest; reply = sp_[0] + " " + c_rest     # it SAID another problem of the same length: the restatement target stays what was heard, the working must follow what was said
        letters = list(reply.encode("latin1")); fb_letters = list(fb_reply.encode("latin1"))
        n = LATENCY + len(letters) * S + 8
        if SPEAK and reply in SPEAK: n = max(n, LATENCY + len(SPEAK[reply]) + 6)        # the reply window lasts as long as the spoken reply
        m = sil.expand(n, -1) + 0.3 * torch.randn(n, sil.shape[-1])
        fb = torch.full((n,), NONE); tg = torch.full((n,), QUIET)
        for i, (c, cf) in enumerate(zip(letters, fb_letters)):
            s0 = LATENCY + i * S                                           # a letter is SAID over S-1 moments, then a quiet moment (so 'll' is two letters)
            tg[s0: s0 + S - 1] = c
            fb[s0 + 1: s0 + 1 + S] = cf                                    # it hears itself say it from the moment it starts
        mels.append(wide(m, img)); fbs.append(fb); tgts.append(tg); t += n
        wins.append((p0, pend, t, reply, say))
    return torch.cat(mels), torch.cat(fbs), torch.cat(tgts), wins


OPS_SHORT = False                                                           # --ops_short: the operand aids are read only in the quiet moments right before the answer (not through the whole reply)
OPS_MAP = {}                                                                # --ops_map: cleaned prompt -> [first operand, second operand]
COT_MAP = {}                                                                # --cot cot_map.json: arithmetic answers as a spoken count (build_cot_map.py)
CHAIN = [0, 0, 0]                                                           # set by fitness_eval: chains scored, final answer right, whole chain right
_NUMW = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())


def _cot(pr, reply): return COT_MAP.get(pr, reply) if COT_MAP else reply


def _ops_rows(wins, T, a):
    """OPERAND training aid: (stream, moment) rows + the two operands for every exchange whose question is in OPS_MAP, in the quiet moments just before it answers (same window as the kind aid)"""
    rb, rt, ta, tb = [], [], [], []
    for b, ws in enumerate(wins):
        for (p0, pend, rend, reply, say) in ws:
            if say in OPS_MAP:
                oa, ob = OPS_MAP[say]; r0 = pend + max(1, LATENCY - 6); r1 = min((rend - 4) if (a.aux_span == "full" and not OPS_SHORT) else (pend + LATENCY), T)
                if r1 > r0: n = r1 - r0; rb += [b] * n; rt += range(r0, r1); ta += [int(oa)] * n; tb += [int(ob)] * n
    t_ = lambda v: torch.tensor(v, dtype=torch.long)
    return (t_(rb), t_(rt), t_(ta), t_(tb))


_CPU_PREV = (time.process_time(), time.monotonic())


def _look_rows(wins, T):
    """LOOKING training aid (--listen): when the reply (or its first words) is part of what was said, note for each of its letters WHERE in the sound it was heard -> (stream, moment it must say it, fraction of the way through)"""
    rb, rt, fr = [], [], []
    for b, ws in enumerate(wins):
        for (p0, pend, rend, reply, say) in ws:
            words = reply.split(" "); hay = " " + say + " "; w = 0; at = 0      # 'at' = letter position of word w inside the reply
            while w < len(words):
                n = len(words) - w
                while n and " " + " ".join(words[w:w + n]) + " " not in hay: n -= 1
                part = " ".join(words[w:w + n])
                if len(part) >= 3 and (w == 0 or n >= 2):                       # the reply's first words, or two-or-more heard words in a row later on
                    j = hay.index(" " + part + " ")
                    for i, c in enumerate(part):
                        t = pend + LATENCY + (at + i) * S
                        if c != " " and t < T: rb.append(b); rt.append(t); fr.append((j + i + 0.5) / max(1, len(say)))
                else: n = 1
                at += len(" ".join(words[w:w + n])) + 1; w += n
    return (torch.tensor(rb, dtype=torch.long), torch.tensor(rt, dtype=torch.long), torch.tensor(fr, dtype=torch.float32))


def _recall_rows(wins, T):
    """MEMORY training aid (--recall): a reply word that is not in the question but was said in an EARLIER turn -> (stream, moment it must say each letter, moment in the sound where that letter was heard)"""
    rb, rt, sp = [], [], []
    for b, ws in enumerate(wins):
        for j, (p0, pend, rend, reply, say) in enumerate(ws):
            if say not in RECALL["asked"]: continue
            at = 0
            for word in reply.split(" "):
                if len(word) >= 3 and word not in _RFILL and " " + word + " " not in " " + say + " ":
                    for (q0, qend, _, _, told) in reversed(ws[:j]):
                        k = (" " + told + " ").find(" " + word + " ")
                        if k >= 0:
                            for i in range(len(word)):
                                t = pend + LATENCY + (at + i) * S
                                if t < T: rb.append(b); rt.append(t); sp.append(q0 + (k + i + 0.5) / max(1, len(told)) * (qend - q0))
                            break
                at += len(word) + 1
    return (torch.tensor(rb, dtype=torch.long), torch.tensor(rt, dtype=torch.long), torch.tensor(sp, dtype=torch.float32))


def _gpu_stats():
    """temperature, SM clock (now / max), power draw and the throttle-reason bit mask from nvidia-smi: shows whether a long run is slowed by heat (0x40/0x20 = thermal, 0x4 = power cap)"""
    import subprocess
    global _CPU_PREV
    try:                                                                    # how many cores this process keeps busy (all threads, user + kernel time) since the last report
        now_c, now_w = time.process_time(), time.monotonic(); pc, pw = _CPU_PREV; _CPU_PREV = (now_c, now_w)
        cpu_txt = f"process CPU {(now_c - pc) / max(now_w - pw, 1e-6):.2f} cores busy ({torch.get_num_threads()} torch threads)"
    except Exception: cpu_txt = ""
    for names in ("temperature.gpu,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.draw,clocks_event_reasons.active", "temperature.gpu,clocks.sm,clocks.max.sm,power.draw,clocks_event_reasons.active", "temperature.gpu,clocks.sm,clocks.max.sm,power.draw,clocks_throttle_reasons.active"):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=" + names, "--format=csv,noheader"], capture_output=True, text=True, timeout=8)
            if r.returncode == 0 and r.stdout.strip(): return r.stdout.strip() + (" | " + cpu_txt if cpu_txt else "")
        except Exception: pass
    return "nvidia-smi unavailable" + (" | " + cpu_txt if cpu_txt else "")


RECALL = None; _RFILL = {"the", "you", "your", "has", "have", "like", "name", "what", "who", "color", "okay"}   # --recall: two-turn practice
CORRUPT_P = 0.0; CHAIN_POOL = {}                                            # --corrupt_p: see make_stream / _split_chain
_CANONW = {"plus", "minus", "double"}                                       # words of the restated problem in 'tally4' chains ('two plus three ...')


def _split_chain(reply):
    """'seven minus three six two five ...' -> ('seven minus three', 'six two five ...'): the restated problem and the working that follows (None for other replies)"""
    w = reply.split()
    k = 3 if (len(w) >= 4 and w[1] in ("plus", "minus")) else 2 if (len(w) >= 3 and w[0] == "double") else 0
    return (" ".join(w[:k]), " ".join(w[k:])) if k else None


def _is_chain(reply):
    w = reply.split(); return len(w) >= 2 and w[-1] in _NUMW and all(x in _NUMW or x in _CANONW for x in w)


def load_items(path, tags, stride=1):
    d = torch.load(path); st = d["stats"]
    import re
    clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()
    pool = (lambda x: F.avg_pool1d(x.T[None], stride, stride, ceil_mode=True)[0].T) if stride > 1 else (lambda x: x)
    its = [(pool((m.float() - st["mean"]) / st["std"]), _cot(clean(me["prompt"]), me["reply"]), clean(me["prompt"])) for m, me in zip(d["mels"], d["meta"]) if me["tag"] in tags]
    return its, st


def load_items_norm(path, tags, stride, st):
    """like load_items, but normalised with the MAIN data's statistics (so extra datasets sit in the same sound space)"""
    import re
    d = torch.load(path); clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()
    pool = (lambda x: F.avg_pool1d(x.T[None], stride, stride, ceil_mode=True)[0].T) if stride > 1 else (lambda x: x)
    return [(pool((m.float() - st["mean"]) / st["std"]), _cot(clean(me["prompt"]), me["reply"]), clean(me["prompt"])) for m, me in zip(d["mels"], d["meta"]) if me["tag"] in tags]


def init_code_(m, K, dev):                                                  # k-means of the 20 ms sound frames of all spoken replies -> the K "sound shapes" the head chooses from
    fr = torch.cat([v.float() for v in SPEAK.values()]).to(dev); g = torch.Generator().manual_seed(0)
    c = fr[torch.randperm(len(fr), generator=g)[:K].to(dev)].clone()
    for _ in range(12):
        idx = torch.cat([torch.cdist(ch, c).argmin(1) for ch in fr.split(50000)]); sm = torch.zeros_like(c).index_add_(0, idx, fr); cnt = torch.zeros(K, device=dev).index_add_(0, idx, torch.ones(len(fr), device=dev))
        c = torch.where(cnt[:, None] > 0, sm / cnt.clamp(min=1)[:, None], c)
    m.t_code.copy_(c); m.t_code_ready.fill_(1); print(f"TALKING: codebook of {K} sound shapes from {len(fr)} frames", flush=True)
SPEAK = {}                                                                  # reply text -> its sound (frames, 40), normalised and at the model frame rate
TCAP = 0                                                                    # --t_cap N: every training batch is exactly N moments long (longer streams are cut, shorter ones padded): no padding to the longest stream, one tensor shape


def batch(items, sil, B, k, stretch=0.0):
    ss = [make_stream(items, sil, k, stretch=stretch) for _ in range(B)]
    T = max(len(s[0]) for s in ss)
    if TCAP:                                                                # a stream is a window of an endless life: a cut-off last exchange only loses its hearing/answer targets (its windows are dropped); the letters before the cut still train
        T = TCAP; ss = [(s[0][:T], s[1][:T], s[2][:T], [w for w in s[3] if w[2] <= T]) for s in ss]
    w0 = ss[0][0].shape[1]; pad = lambda n: torch.cat([sil.expand(n, -1), torch.zeros(n, w0 - sil.shape[1])], 1) if w0 > sil.shape[1] else sil.expand(n, -1)
    M = torch.stack([torch.cat([s[0], pad(T - len(s[0]))]) for s in ss])
    FB = torch.stack([torch.cat([s[1], torch.full((T - len(s[1]),), NONE)]) for s in ss])
    TG = torch.stack([torch.cat([s[2], torch.full((T - len(s[2]),), -100)]) for s in ss])
    return M, FB, TG, [s[3] for s in ss]


def train(a):
    global LATENCY, S, STRIDE, GAP_SCALE, RECIPE, TCAP, RECALL
    TCAP = max(0, a.t_cap)
    import os as _o2
    if _o2.name == "nt":                                                    # training is CPU-launch bound: let it win against OneDrive / virus scans that sync new files (a 290 MB data upload once slowed a run 3x)
        try:
            import ctypes as _ct; _k = _ct.WinDLL("kernel32", use_last_error=True); _k.GetCurrentProcess.restype = _ct.c_void_p; _k.SetPriorityClass.argtypes = [_ct.c_void_p, _ct.c_uint32]; _k.SetPriorityClass.restype = _ct.c_int
            if _k.SetPriorityClass(_k.GetCurrentProcess(), 0x8000): print("process priority: above normal", flush=True)
        except Exception: pass
    if a.cot:
        import json as _json; OPS_MAP.clear(); (OPS_MAP.update(_json.load(open(a.ops_map))) if a.ops_map else None); COT_MAP.clear(); COT_MAP.update(_json.load(open(a.cot))); print(f"COUNTING style arithmetic: {len(COT_MAP)} prompts answer with a spoken count (scoring = last word)", flush=True)
    RECIPE = load_recipe(a.recipe) if a.recipe else None
    if RECIPE is not None:
        for k_, v_ in dict(RECIPE.get("PARAMS", {})).items():                   # numeric settings of the recipe override the command line (clamped to sane ranges)
            if k_ in RECIPE_KEYS: lo_, hi_ = RECIPE_KEYS[k_]; setattr(a, k_, float(min(hi_, max(lo_, float(v_)))))
            elif k_ == "aux_span" and v_ in ("pre", "full"): a.aux_span = v_
        print("recipe:", a.recipe, "->", {k_: getattr(a, k_) for k_ in list(RECIPE_KEYS) + ["aux_span"]}, flush=True)
    STRIDE = a.stride; GAP_SCALE = a.gap_scale
    if a.stride > 1: S = max(2, 4 // a.stride)
    LATENCY = a.latency // a.stride                                                    # pause between the end of a question and the first letter
    torch.set_num_threads(a.threads); random.seed(a.seed); torch.manual_seed(a.seed)
    if a.cudnn_bench: torch.backends.cudnn.benchmark = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    apply_gpu_fraction()                                                    # CTM_GPU_FRACTION caps this process's GPU memory (unset: no cap)
    a.listen = a.listen or a.look2                                          # two looks are a listening memory too
    if a.init and not os.path.isfile(a.init): raise SystemExit(f"init {a.init} does not exist")
    need_ = [p_ for p_ in (a.data2 or "").split(",") + (a.math_test or "").split(",") if p_]; waited_ = 0
    while (miss_ := [p_ for p_ in need_ if not os.path.isfile(p_)]) and waited_ < 1800:      # the relay agent only waits for files that are whole arguments, not names inside these comma lists
        if waited_ % 300 == 0: print("waiting for data that is still syncing:", " ".join(sorted(set(miss_))), flush=True)
        time.sleep(30); waited_ += 30
    items, st = load_items(a.data, a.voice.split(","), a.stride); test, _ = load_items(a.test_data or a.data, a.test_voice.split(","), a.stride)
    und_ids = set()                                                         # items of the understanding school (data_und*): their replies depend on what was just said, so they are NOT fixed "answer classes"
    RECALL = None
    if a.recall:
        rc_ = load_items_norm(a.recall, ["v0"], a.stride, st)
        RECALL = dict(pairs=[(rc_[i_], rc_[i_ + 1]) for i_ in range(0, len(rc_) - 1, 2)], p=a.recall_p)
        RECALL["asked"] = {q_[2] for _, q_ in RECALL["pairs"]}
        if a.recall_first != 0.5: RECALL["first"] = float(a.recall_first); print(f"MEMORY practice: with two facts, the OLDER one is asked about {a.recall_first:.0%} of the time", flush=True)
        if a.recall_update_mix: RECALL["mix"] = float(a.recall_update_mix); print(f"MEMORY practice: {a.recall_update_mix:.0%} of the changed facts also have another thing mentioned", flush=True)
        if a.recall_update: RECALL["update"] = float(a.recall_update); print(f"MEMORY practice: {a.recall_update:.0%} of it is a fact that was CHANGED (the newer value is right)", flush=True)
        if a.recall_multi: RECALL["multi"] = float(a.recall_multi); print(f"MEMORY practice: {a.recall_multi:.0%} of it has two facts before the question", flush=True)
        print(f"MEMORY practice: {len(RECALL['pairs'])} two-turn conversations, in {a.recall_p:.0%} of streams; recall memory {'ON' if a.recall_mem else 'off'}", flush=True)
    if a.data2:                                                             # an extra practice set (e.g. the math school), in the same sound space
        loaded_ = {}; extra = []                                            # a file listed twice counts double in practice (loaded once)
        for p_ in a.data2.split(","):
            if p_ not in loaded_: loaded_[p_] = load_items_norm(p_, a.data2_tags.split(","), a.stride, st)
            extra += loaded_[p_]
            if p_.startswith("data_und"): und_ids.update(id(it_) for it_ in loaded_[p_])
        if a.data2_n and len(extra) > a.data2_n: random.Random(7).shuffle(extra); extra = extra[:a.data2_n]
        items = items + extra; print(f"extra practice set {a.data2}: {len(extra)} utterances added ({len(extra) / len(items):.0%} of the practice)", flush=True)
    sil = ((st["floor"] - st["mean"]) / st["std"])[None]
    if a.talk and a.speak_w > 0 and os.path.isfile(a.speak_mels):
        sd_ = torch.load(a.speak_mels); SPEAK.clear()
        for t_, m_ in sd_.items(): x_ = (m_.float() - st["mean"]) / st["std"]; SPEAK[t_] = F.avg_pool1d(x_.T[None], a.stride, a.stride, ceil_mode=True)[0].T if a.stride > 1 else x_
        print(f"TALKING: {len(SPEAK)} replies have a spoken version (Piper); sound loss weight {a.speak_w}" + (" (head only)" if a.speak_detach else ""), flush=True)
    global EYES; EYES = None; ey_tr = ey_un = None
    if a.eyes:                                                              # picture questions: question audio is rendered once, scenes are drawn fresh every time
        import re as _r2; ed = torch.load(a.eyes); c3 = lambda q: _r2.sub(r"\s+", " ", _r2.sub(r"[^a-z' ]", " ", q.lower())).strip()
        pool2 = (lambda x: F.avg_pool1d(x.T[None], a.stride, a.stride, ceil_mode=True)[0].T) if a.stride > 1 else (lambda x: x); tr_, un_ = [], []
        for m_, me in zip(ed["mels"], ed["meta"]):
            if me["tag"] not in a.voice.split(","): continue
            bk = ed["bank"][me["pair"]]; row = (pool2((m_.float() - st["mean"]) / st["std"]), c3(bk["text"]), bk["kind"], bk["arg"]); (tr_ if bk["split"] == "train" else un_).append(row)
        EYES = dict(items=tr_, p=a.eyes_p); ey_tr = dict(items=tr_, p=1.0); ey_un = dict(items=un_, p=1.0); print(f"eyes: {len(tr_)} trained-wording and {len(un_)} unseen-wording question recordings; {a.eyes_p:.0%} of exchanges are picture questions", flush=True)
    global SPLICE, ECHO, PICK; SPLICE = None; ECHO = None; PICK = None
    if a.pick:                                                              # picking words out of whole sentences; cue renderings w0,w1 train, w2 held out
        PICK = dict(cue=trim_bank(a.pick, st, sil[0], ("w0", "w1")), test=trim_bank(a.pick, st, sil[0], ("w2",)), p=a.pick_p)
        print(f"picking exercise: {a.pick_p:.0%} of exchanges are 'last <sentence>' / 'number <sentence>' -> that word", flush=True)
    if a.echo:                                                              # word school: training renderings w0,w1; w2 is NEVER trained on (not even through splicing)
        bank = trim_bank(a.echo, st, sil[0], ("w0", "w1")); test_bank = trim_bank(a.echo, st, sil[0], ("w2",)); words = sorted(w for w in bank if w in test_bank and w != "say")
        if a.echo_vocab:                                                    # start small (like a child): numbers first, then the commonest words of the questions
            import collections as _co
            freq = _co.Counter(w for _, _, say_ in items for w in say_.split()); nums = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
            have = set(words); ordered = [w for w in nums if w in have] + sorted((w for w in have if w not in nums), key=lambda w: (-freq[w], w)); words = ordered[:a.echo_vocab]
            print(f"word school vocabulary: {len(words)} words: {' '.join(words[:40])}", flush=True)
        ECHO = dict(bank=bank, test=test_bank, words=words, p=a.echo_p, n=a.echo_n)
        if a.echo_natural:
            ECHO.update(nat=natural_bank(a.echo_natural, st, ("w0", "w1"), a.stride), nat_test=natural_bank(a.echo_natural, st, ("w2",), a.stride), nat_p=a.echo_nat_p)
            print(f"word school: naturally spoken 'say <word>' for {len(ECHO['nat'])} words, used for {a.echo_nat_p:.0%} of the single-word exercises (rendering w2 held out)", flush=True)
        print(f"word school: {len(words)} words, {a.echo_p:.0%} of exchanges are 'say <1..{a.echo_n} words>'; rendering w2 held out for the echo test", flush=True)
    if a.splice:                                                            # words recorded alone -> trimmed word bank; sentences are spliced from them during training
        bank = trim_bank(a.splice, st, sil[0], ("w0", "w1") if a.echo else ("w0", "w1", "w2"))
        import json as _j; pool = _j.load(open(a.splice_pool)); SPLICE = dict(pool=pool, bank=bank, p=a.splice_p)
        print(f"splice: {len(bank)} words in the bank (mean {sum(len(v[0]) for v in bank.values()) / len(bank):.0f} frames after trimming), pool of {len(pool)} grammar frames, {a.splice_p:.0%} of exchanges are spliced", flush=True)
    import re as _re; global KINDS; KMAP = {}
    if a.kind_w > 0:
        import importlib; _c2 = lambda q: _re.sub(r"\s+", " ", _re.sub(r"[^a-z' ]", " ", q.lower())).strip()
        KMAP = {_c2(q): k for q, k in importlib.import_module(a.kind_mod).kind_of().items()}
        if SPLICE is not None: KMAP.update({_c2(q_): k_ for k_, q_, _ in SPLICE['pool']})         # spliced questions carry their kinds too
        KINDS = sorted(set(KMAP.values())); print(f"{len(KINDS)} question kinds:", KINDS, flush=True)
    if a.core == "ctm":
        ck0 = torch.load(a.init, map_location="cpu") if a.init else {}; c0 = ck0.get("cfg", {}) if isinstance(ck0, dict) else {}
        cfg = dict(core="stream_ctm", n=c0.get("n", 512), n_in=c0.get("n_in", 48), n_fb=c0.get("n_fb", 16), n_out=c0.get("n_out", 64), spont=a.spont)
    elif a.core == "pipe":
        cfg = dict(core="pipe", motor=a.motor, pipe_inner=int(a.inner), pipe_place=int(a.place), pipe_axis=int(a.axis_only), talk=a.talk, talk_att=a.talk_att, talk_vq=a.talk_vq, pipe_noise=a.pipe_noise, pipe_listen=(2 if a.look2 else int(a.listen)), pipe_area=int(a.area), pipe_predict=int(a.predict_w > 0), pipe_recall=int(a.recall_mem) * ((2 if a.recall_gate else 1) + (2 if a.recall_wide else 0)), pipe_recency=int(a.recall_mem and a.recall_recency), pipe_topdown=a.topdown, pipe_episode=int(a.recall_mem) * (2 if a.recall_match else int(a.recall_episode)), pipe_area_h=a.area_h, pipe_area_l=a.area_l, pipe_hear_at=(a.hear_at if a.hear_at >= 0 else None), stride=a.stride, ca_g=a.ca_g, ca_c=a.ca_c, pipe_l=a.pipe_l, ca_k=a.ca_k, spont=a.spont, pipe_chunk=a.pipe_chunk, pipe_sep=a.pipe_sep, pipe_dbl=a.pipe_dbl, pipe_scan=a.pipe_scan, pipe_mouth=a.pipe_mouth, pipe_dw=a.pipe_dw, pipe_rates=([int(v) for v in a.pipe_rates.split(",")] if a.pipe_rates else None), pipe_spatial=a.pipe_spatial, pipe_aux=(len({it_[1] for it_ in items if id(it_) not in und_ids and not (a.aux_skip_chain and COT_MAP and _is_chain(it_[1]))}) if a.aux_w > 0 else 0), pipe_kind=(len(KINDS) if a.kind_w > 0 else 0), pipe_eye=(768 if a.eyes else 0), pipe_ops=(42 if a.ops_w > 0 else 0), pipe_opsg=(42 if a.opsg_w > 0 else 0))
    elif a.core == "two":
        cfg = dict(core="two", ca_g=a.ca_g, ca_c=a.ca_c, ca_gh=a.ca_gh, spont=a.spont)
    elif a.core == "cai":
        cfg = dict(core="streami", ca_g=a.ca_g, ca_c=a.ca_c, ca_hex=a.ca_hex, spont=a.spont)
    elif a.core == "ca2":
        cfg = dict(core="stream2", ca_g=a.ca_g, ca_c=a.ca_c, spont=a.spont)
    elif a.core == "ca4":
        cfg = dict(core="stream4", ca_g=a.ca_g, ca_w=a.ca_w, ca_c=a.ca_c, spont=a.spont)
    else:
        cfg = dict(core="stream", ca_g=a.ca_g, ca_c=a.ca_c, ca_hex=a.ca_hex, spont=a.spont, ca_k=a.ca_k, ca_sep=a.ca_sep, ca_fast=not a.ca_slow, ca_persist=a.ca_persist)
    m = build(cfg).to(dev); m.silence.copy_(sil[0].to(dev)); m.ckpt = a.ckpt
    if a.gru_graph and getattr(m, "motor_n", 0) and dev == "cuda": m.gru_graph = True; print("speech-area GRU as CUDA graphs", flush=True)
    if a.gru_timing:
        import gru_fast as _gf_; _gf_.TIMING = []
    if a.fast_gru and getattr(m, "motor_n", 0) and dev == "cuda": m.gru_fast = True; print("speech-area GRU: tensor-core step kernels (gru_fast.py) in training", flush=True)
    if a.fast_core:                                                         # the persistent-kernel version of the pipes core (pipes_fast.py)
        import pipes_fast; pipes_fast.IMPL[0] = a.fast_impl; pipes_fast.WST[0] = max(1, a.wgrad_stride)
        if a.fast_impl in (4, 5, 6, 7, 8): import pipes_fast4; pipes_fast4.DELTA[0] = max(1, a.pchunk); pipes_fast4.FAST[0] = a.pmath; print(f"fast core kernels v{a.fast_impl}: time chunks of {a.pchunk} moments, math {a.pmath or 'accurate'}", flush=True)
        if a.wgrad_stride > 1: print(f"pipes weight gradients from every {a.wgrad_stride}th moment only (scaled up)", flush=True)
        if a.core == "pipe" and pipes_fast.supported(m): m.fast_core = True; m.fast_amin = a.amin; print(f"FAST CORE on (persistent kernels, amin {a.amin})", flush=True)
        else: print("fast core not supported for this layout: using the PyTorch path", flush=True)
    if a.init:
        sd = torch.load(a.init, map_location=dev); sd = sd.get("model", sd)
        if a.core == "ctm" and not any(k.startswith("net.") for k in sd): sd = {"net." + k: v for k, v in sd.items()}
        own = m.state_dict(); keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        if not a.grow and not a.grow_grid:                                  # a WIDER NEIGHBOURHOOD (--ca_k 5 from a k3 brain): old kernels sit in the middle of zeros = exactly the same function at the start
            npad, shp = 0, None
            for k_, v_ in sd.items():
                if k_ in own and own[k_].shape != v_.shape and v_.dim() == 5 and own[k_].dim() == 5 and own[k_].shape[:2] == v_.shape[:2] and all(a_ >= b_ and (a_ - b_) % 2 == 0 for a_, b_ in zip(own[k_].shape[2:], v_.shape[2:])):
                    w_ = torch.zeros_like(own[k_]); w_[(slice(None), slice(None)) + tuple(slice((a_ - b_) // 2, (a_ - b_) // 2 + b_) for a_, b_ in zip(own[k_].shape[2:], v_.shape[2:]))] = v_
                    keep[k_] = w_; npad += 1; shp = (tuple(v_.shape[2:]), tuple(own[k_].shape[2:]))
            if npad: print(f"WIDER NEIGHBOURHOOD: {npad} kernels zero-padded from {shp[0]} to {shp[1]} (same function at the start)", flush=True)
        if not a.grow and not a.grow_grid and "ear.weight" in sd and "ear.weight" in own and sd["ear.weight"].shape != own["ear.weight"].shape:     # wider ear INPUT: keep what it already knew
            w = own["ear.weight"].clone(); o = sd["ear.weight"]; w[:, :o.shape[1]] = o; w[:, o.shape[1]:] = 0; keep["ear.weight"] = w
        gm_ = {}
        if a.grow_motor and a.motor > a.grow_motor:
            gm_ = grow_motor(sd, own, a.grow_motor, a.motor); keep.update(gm_); print(f"SPEECH AREA WIDENED from {a.grow_motor} to {a.motor} units: {len(gm_)} tensors grown (old function kept, new units write nothing yet)", flush=True)
        if a.grow_grid:
            keep = grow_grid(sd, own, a.grow_grid, a.ca_g); print(f"GRID GROWN from {a.grow_grid}^3 to {a.ca_g}^3 cells: {len(keep)} tensors carried over (old cells keep their corner, new shell untuned)", flush=True)
        elif a.grow:
            keep = {**grow_pipes(sd, own, a.ca_g), **gm_}; print(f"GROWN from {sd['layers.0.cell'].shape[1]} to {a.ca_c} channels: {len(keep)} tensors carried over; new connections into old parts start at zero", flush=True)
        m.load_state_dict(keep, strict=False); print(f"init: {len(keep)} tensors from {a.init} (mouth is new: 256 letters + QUIET)", flush=True)
        if getattr(m, "hear_area", None) is not None and not any(k_.startswith("hear_area.") for k_ in keep) and os.path.isfile("hear_pre.pt"):      # a hearing area pre-trained on the PC (evalout/hear_pre.py)
            hp_ = torch.load("hear_pre.pt", map_location=dev); m.hear_area.load_state_dict({k_: v_ for k_, v_ in hp_.items() if not k_.startswith("lin.")}); m.hear_head.load_state_dict({"weight": hp_["lin.weight"], "bias": hp_["lin.bias"]})
            print("init: hearing area + hearing head from hear_pre.pt", flush=True)
    if a.init_hear and hasattr(m, "hear"):
        sdh = torch.load(a.init_hear, map_location=dev); sdh = sdh.get("model", sdh); own = m.hear.state_dict()
        kh = {k: v for k, v in sdh.items() if k in own and own[k].shape == v.shape}; m.hear.load_state_dict(kh, strict=False)
        print(f"hearing area: {len(kh)} tensors from {a.init_hear}", flush=True)
    if a.init_lang and hasattr(m, "lang"):                                  # the language area starts as a speaker that already talks
        sdl = torch.load(a.init_lang, map_location=dev); sdl = sdl.get("model", sdl); own = m.lang.state_dict()
        kl = {k: v for k, v in sdl.items() if k in own and own[k].shape == v.shape}
        if "ear.weight" in sdl:                                             # its old ear heard [sound 40 | own letter 16]; keep the own-letter part
            w = own["ear.weight"].clone(); w[:, 16:32] = sdl["ear.weight"][:, 40:56]; kl["ear.weight"] = w
        m.lang.load_state_dict(kl, strict=False); print(f"language area: {len(kl)} tensors from {a.init_lang}", flush=True)
    tgt = m.lang if hasattr(m, "lang") else m                              # in the two-area brain: slow cells in the LANGUAGE area
    if a.slow and hasattr(tgt, "raw_tau"):
        with torch.no_grad(): tgt.raw_tau[:, -a.slow:] = 10.0               # tau = 1.5 + 4*softplus(10) ~ 41.5 moments
        print(f"{a.slow} of {tgt.C} signal channels made slow (memory)", flush=True)
    pg_ = m.parameters()
    had_ = {k_.split(".")[0] for k_ in keep} if a.init else set()          # 5x ONLY for a part the starting checkpoint does not have yet: kept on in every continuation run it made those weights grow without end (hear_area 220 -> 332, listen 209 -> 310 over four runs) until hearing broke (hear-ctc .28 -> .75)
    fast_ = [n_ for n_ in ("listen", "hear_area") if getattr(m, n_, None) is not None and n_ not in had_]
    print(f"added parts learning 5x faster (new in this run): {fast_ or 'none'}", flush=True)
    new_rc_ = a.recall_mem and not (a.init and any(k_.startswith("listen.rc_") for k_ in keep))      # the recall memory is new in this run
    new_gate_ = a.recall_mem and a.recall_gate and not (a.init and any(k_.startswith("listen.rc_gate") for k_ in keep))
    new_wide_ = a.recall_mem and a.recall_wide and not (a.init and any(k_.startswith("listen.rw_") for k_ in keep))
    if new_wide_: m.listen.rw_q.load_state_dict(m.listen.wq.state_dict()); print("wide recall reader is new in this run (its query starts as a copy of the within-turn query)", flush=True)
    new_td_ = bool(a.topdown) and not (a.init and any(k_.startswith("td_") for k_ in keep))      # the feedback path is new in this run
    if new_td_: print("top-down feedback is new in this run", flush=True)
    isfast_ = lambda n_: (new_td_ and a.td_fast and n_.startswith("td_")) or n_.split(".")[0] in fast_ or (new_rc_ and n_.startswith("listen.rc_")) or (new_gate_ and n_.startswith("listen.rc_gate")) or (new_wide_ and n_.startswith("listen.rw_")) or (new_ep_ and n_.startswith("listen.rc_ep")) or (a.recall_mem and a.recall_recency and n_.startswith("listen.rc_age") and not (a.init and any(k_.startswith("listen.rc_age") for k_ in keep)))
    it0_keep = None; keep_imp_ = None
    if new_gate_: print("retrieval gate is new in this run", flush=True)
    new_ep_ = a.recall_mem and (a.recall_episode or a.recall_match) and not (a.init and any(k_.startswith("listen.rc_ep") for k_ in keep))
    if new_ep_: print("sentence cue is new in this run", flush=True)
    new_age_ = a.recall_mem and a.recall_recency and not (a.init and any(k_.startswith("listen.rc_age") for k_ in keep))
    if new_age_: print("sense of newness is new in this run", flush=True)
    if fast_ or (new_td_ and a.td_fast) or new_rc_ or new_gate_ or new_wide_ or new_ep_ or (a.recall_mem and a.recall_recency):                                                    # the added parts start from little or nothing: they learn 5x faster than the rest
        pg_ = [dict(params=[p_ for n_, p_ in m.named_parameters() if not isfast_(n_)]), dict(params=[p_ for n_, p_ in m.named_parameters() if isfast_(n_)], mult=5.0)]
    if a.axis_only:                                                                  # six-neighbour pipes: zero the 20 off-axis taps AGAIN after the init weights were loaded (the first mask came before the load)
        msk_ = torch.zeros(1, 1, 3, 3, 3); msk_[0, 0, 1, 1, 1] = 1
        for d_ in (-1, 1): msk_[0, 0, 1 + d_, 1, 1] = msk_[0, 0, 1, 1 + d_, 1] = msk_[0, 0, 1, 1, 1 + d_] = 1
        with torch.no_grad():
            for n_, p_ in m.named_parameters():
                if n_.startswith("layers.") and n_.endswith("pipes.0.weight") and p_.dim() == 5:
                    if a.axis_fold: p_[:, :, 1, 1, 1] += (p_ * (1 - msk_.to(device=p_.device, dtype=p_.dtype))).sum(dim=(2, 3, 4))      # fold the 20 off-axis taps into the centre tap (keeps the response to a constant field) before cutting them
                    p_.mul_(msk_.to(device=p_.device, dtype=p_.dtype))
    if a.prune > 0:                                                                  # SPARSE TRAINING (hardware: a zero weight is a skipped multiply): zero the P% smallest weights of every big tensor and keep them zero
        for n_, p_ in m.named_parameters():
            if p_.dim() < 2 or n_.endswith(".cell") or p_.numel() < 1000: continue
            with torch.no_grad():
                th_ = p_.abs().flatten().float().kthvalue(max(1, int(p_.numel() * a.prune / 100))).values; mk_ = (p_.abs() > th_).to(p_.dtype); p_.mul_(mk_)
            p_.register_hook(lambda g_, mk_=mk_: g_ * mk_)
        print(f"prune: {a.prune}% of every big tensor held at zero", flush=True)
    if a.bwd_hw:                                                                     # HARDWARE BACKWARD PASS: noisy / low-bit error signals and weight updates (see bwd_hw.py); forward stays exact
        import bwd_hw; bwd_hw.apply(m, a.bwd_hw)
    opt = torch.optim.AdamW(pg_, lr=a.lr, weight_decay=1e-4, fused=bool(a.fast_loss and dev == "cuda"))
    if a.axis_taper > 0:                                                             # AXIS TAPER: the 20 off-axis taps of every depthwise pipe kernel fade to zero over this many steps (x0.001), then are cut: a gentle road to the six-neighbour core
        off_ = torch.ones(1, 1, 3, 3, 3); off_[0, 0, 1, 1, 1] = 0
        for d_ in (-1, 1): off_[0, 0, 1 + d_, 1, 1] = off_[0, 0, 1, 1 + d_, 1] = off_[0, 0, 1, 1, 1 + d_] = 0
        tp_ = [0, 0.001 ** (1.0 / a.axis_taper)]
        def taper_hook_(optimizer_, args_, kwargs_):
            tp_[0] += 1
            with torch.no_grad():
                for n_, p_ in m.named_parameters():
                    if n_.startswith("layers.") and n_.endswith("pipes.0.weight") and p_.dim() == 5:
                        o_ = off_.to(device=p_.device, dtype=p_.dtype); p_.mul_(1 - o_ * (1 - (tp_[1] if tp_[0] < a.axis_taper else 0.0)))
        opt.register_step_post_hook(taper_hook_); print(f"axis taper: off-axis pipe taps fade out over {a.axis_taper} steps", flush=True)
    w = torch.ones(257, device=dev); w[QUIET] = a.quiet_w                 # staying quiet is most moments; letters matter more
    t0 = time.monotonic(); it = 0; best = -1
    global CORRUPT_P, CHAIN_POOL, OPS_SHORT
    CORRUPT_P = a.corrupt_p; CHAIN_POOL = {}; OPS_SHORT = a.ops_short
    if CORRUPT_P > 0:
        for r_ in sorted({r0 for _, r0, _ in items if COT_MAP and _is_chain(r0)}):
            sp_ = _split_chain(r_)
            if sp_ is not None: CHAIN_POOL.setdefault(len(sp_[0]), []).append(sp_)
        print(f"CORRUPTED SAYING: {CORRUPT_P:.0%} of restated problems continue as another problem of the same restatement length ({sum(len(v) for v in CHAIN_POOL.values())} chains in {len(CHAIN_POOL)} length classes)", flush=True)
    ans = {r: i for i, r in enumerate(sorted({it_[1] for it_ in items if id(it_) not in und_ids and not (a.aux_skip_chain and COT_MAP and _is_chain(it_[1]))}))}; params = list(m.parameters()); w0_ = [p_.detach().clone() for p_ in params]      # (w0_: for the LEARNED line at the end)      # --aux_skip_chain: chains are not answer classes (also keeps them out of the --fast_loss targets)
    ema = [q.detach().clone() for q in params] if a.ema > 0 else None; bad_run = 0
    amp_tried = [0, 0]
    scaler = torch.amp.GradScaler('cuda', enabled=(a.amp16 and dev == 'cuda'))                     # fp16 needs loss scaling (T4 GPUs have no fast bf16)
    if a.gpu_skip and a.fast_loss and not a.amp16 and dev == 'cuda':        # a scale-1 'scaler' only so the fused optimiser can skip a non-finite step ON THE GPU (no synchronisation per step)
        scaler = torch.amp.GradScaler('cuda', enabled=True, init_scale=1.0, growth_factor=1.0000001, backoff_factor=0.9999999, growth_interval=10 ** 9)
    import os as _os, sys as _sys; auto = a.out + ".auto"; _av = _sys.argv[1:]; _skip = {i for i, x_ in enumerate(_av) if x_ == "--fast_core" or x_ == "--fast_impl" or x_ == "--pchunk" or x_ == "--pmath" or x_ == "--fast_gru" or (i > 0 and _av[i - 1] in ("--fast_impl", "--pchunk", "--pmath"))}; sig = " ".join(x_ for i, x_ in enumerate(_av) if i not in _skip)        # AUTOSAVE (the fast core is the same maths: a run may switch to it and carry on): a run cut off by a reboot / closed window carries on where it was
    if a.autosave_min > 0 and not a.bench and _os.path.isfile(auto):
        try:
            ck_ = torch.load(auto, map_location=dev, weights_only=False)
            if ck_["sig"] == sig:                                           # only the very same run (same command line) may resume
                m.load_state_dict(ck_["model"]); opt.load_state_dict(ck_["opt"]); it = ck_["it"]; t0 = time.monotonic() - ck_["elapsed"]
                if ema is not None and ck_["ema"] is not None: [e_.copy_(s_) for e_, s_ in zip(ema, ck_["ema"])]
                print(f"RESUMED from {auto}: {ck_['elapsed'] / 60:.1f} of {a.minutes:g} minutes were already done (it {it})", flush=True)
        except Exception as ex_: print(f"autosave {auto} unusable ({ex_}); starting afresh", flush=True)
    next_auto = time.monotonic() + a.autosave_min * 60
    if a.n_items:                                                           # CAPACITY test: practise only N phrasings (all their renderings); the answer list stays the full one
        says_ = sorted({s_ for _, _, s_ in items}); keep_ = set(random.Random(123).sample(says_, min(a.n_items, len(says_)))); items = [x_ for x_ in items if x_[2] in keep_]
        print(f"capacity test: training on {len(keep_)} phrasings only", flush=True)
    print(f"{len(items)} training utterances; streams of {a.k} exchanges; S={S}, latency={LATENCY}", flush=True)
    def get_batch():                                                        # one training batch on the CPU (also run by the data thread with --fast_loss)
        M, FB, TG, wins = batch(items, sil, a.bs, a.k, a.stretch)
        if a.fb_noise > 0:                                                  # noisy teacher forcing: sometimes it 'hears itself say' a wrong letter, so it cannot just copy its last letter (and recovers from slips when running free)
            bad = (FB != NONE) & (torch.rand(FB.shape) < a.fb_noise); FB = torch.where(bad, torch.randint(97, 123, FB.shape, dtype=FB.dtype), FB)
        if a.specaug:                                                       # SpecAugment: blank a few frequency bands and short time spans (so it cannot lean on exact recordings)
            for b in range(M.shape[0]):
                for _ in range(2):
                    wd = random.randint(0, 5); f0 = random.randint(0, 40 - wd); M[b, :, f0:f0 + wd] = 0
                for _ in range(3):
                    wd = random.randint(0, max(1, 8 // a.stride)); t1 = random.randint(0, max(0, M.shape[1] - wd)); M[b, t1:t1 + wd] = 0
        if RECIPE is not None and "augment" in RECIPE:                       # the recipe's own data augmentation (sound frames M, echo letters FB); shapes must not change
            M2, FB2 = RECIPE["augment"](M, FB, TG, wins)
            if M2.shape != M.shape or FB2.shape != FB.shape or not bool(torch.isfinite(M2).all()): raise ValueError("recipe augment() returned a bad shape / non-finite values")
            M, FB = M2.float(), FB2.long()
        if a.pad_to > 1 and M.shape[1] % a.pad_to:                          # same shapes every step (so cuDNN's autotuning is done once)
            n = a.pad_to - M.shape[1] % a.pad_to; Bn = M.shape[0]
            M = torch.cat([M, (torch.cat([sil, torch.zeros(1, M.shape[2] - sil.shape[1])], 1) if M.shape[2] > sil.shape[1] else sil)[None].expand(Bn, n, -1)], 1); FB = torch.cat([FB, torch.full((Bn, n), NONE, dtype=FB.dtype)], 1); TG = torch.cat([TG, torch.full((Bn, n), -100, dtype=TG.dtype)], 1)
        return M, FB, TG, wins

    if a.bench_data > 0:                                                    # the data pipeline alone: how many batches per second can the (single) producer thread deliver?
        import fastloss; tt = []
        for i_ in range(a.bench_data + 2):
            ta_ = time.monotonic(); b_ = get_batch(); tb_ = time.monotonic(); pre_ = fastloss.prep(b_[3], b_[2], a, S, LATENCY, QUIET, ans, KMAP, KINDS, RECIPE); tc_ = time.monotonic()
            if (a.ops_w > 0 or a.opsg_w > 0) and OPS_MAP: pre_['ops'] = _ops_rows(b_[3], b_[2].shape[1], a)
            td_ = time.monotonic()
            if dev == "cuda": b_ = (b_[0].pin_memory(), b_[1].pin_memory(), b_[2].pin_memory(), b_[3])
            te_ = time.monotonic()
            if i_ >= 2: tt.append((tb_ - ta_, tc_ - tb_, td_ - tc_, te_ - td_))
        mean_ = [sum(x_[j] for x_ in tt) / len(tt) for j in range(4)]
        print(f"BENCH_DATA {len(tt)} batches: get_batch {mean_[0]:.3f} s | fastloss.prep {mean_[1]:.3f} s | ops rows {mean_[2]:.3f} s | pin_memory {mean_[3]:.3f} s | total {sum(mean_):.3f} s per batch = {1 / sum(mean_):.1f} batches/s (one thread; the GPU step is ~0.24 s)", flush=True); return
    bq = None
    if a.fast_loss:                                                         # data + loss layout prepared on the CPU in a background thread, GPU work without round trips (fastloss.py)
        import fastloss, queue as _q, threading as _th
        bq = _q.Queue(maxsize=3)
        def _producer():
            while True:
                try:
                    b_ = get_batch(); pre_ = fastloss.prep(b_[3], b_[2], a, S, LATENCY, QUIET, ans, KMAP, KINDS, RECIPE)
                    if (a.ops_w > 0 or a.opsg_w > 0) and OPS_MAP: pre_['ops'] = _ops_rows(b_[3], b_[2].shape[1], a)
                    if a.listen: pre_['look'] = _look_rows(b_[3], b_[2].shape[1])
                    if dev == "cuda": b_ = (b_[0].pin_memory(), b_[1].pin_memory(), b_[2].pin_memory(), b_[3])
                    bq.put((b_, pre_))
                except Exception as e_: bq.put(e_); return
        _th.Thread(target=_producer, daemon=True).start()
    if a.rl_only:                                                           # reward changes what it CHOOSES to say: only the speech area, its memory look and the mouth learn
        train_ = ("motor", "listen.", "mouth")
        for n_, p_ in m.named_parameters(): p_.requires_grad_(n_.startswith(train_))
        print(f"REWARD ONLY: {sum(p_.requires_grad for p_ in m.parameters())} of {len(params)} tensors learn (speech area, memory look, mouth); mode {a.rl_reward}, {a.rl_tries} tries per question", flush=True)
        rl_seen = [0.0, 0.0, 0.0, 0]
    def done_share(): return it / a.max_steps if a.max_steps else (time.monotonic() - t0) / (a.minutes * 60)    # how far through the run (schedules follow it)
    while done_share() < 1:
        if a.recall_switch > 0 and RECALL is not None and not RECALL.get("switched") and done_share() >= a.recall_switch:
            RECALL["switched"] = True
            if a.recall_p_end >= 0: RECALL["p"] = a.recall_p_end
            if a.recall_multi_end >= 0: RECALL["multi"] = a.recall_multi_end
            print(f"MEMORY practice SWITCHED at {(time.monotonic() - t0) / 60:.1f} min: streams {RECALL['p']:.0%}, two facts {RECALL.get('multi', 0):.0%}", flush=True)
        if a.autosave_min > 0 and not a.bench and time.monotonic() >= next_auto:
            next_auto = time.monotonic() + a.autosave_min * 60
            try: torch.save(dict(sig=sig, model=m.state_dict(), opt=opt.state_dict(), ema=ema, it=it, elapsed=time.monotonic() - t0), auto + ".tmp"); _os.replace(auto + ".tmp", auto)
            except OSError as ex_: print(f"autosave failed ({ex_}); training goes on", flush=True)
        it += 1
        if a.bench_ab > 0:                                                  # kernels v2 / v5 alternate block by block; the clock of the card drifts, the neighbouring blocks share it
            import pipes_fast as _pfab
            bi_ = (it - 1) // a.bench_ab
            if (it - 1) % a.bench_ab == 0:
                torch.cuda.synchronize(); now_ = time.monotonic()
                if a.gru_timing: __import__('gru_fast').report(f'before block {bi_}')
                if it > 1: print(f"BENCH_AB block {bi_ - 1} {'' if a.ab_gru else 'kernels v'}{_ab_impl}: {(now_ - _ab_t) / a.bench_ab:.3f} s per step | {_gpu_stats() if '_gpu_stats' in globals() else ''}", flush=True)
                _ab_t = now_
                if bi_ >= 10: return
            if a.ab_gru: _ab_impl = 'GRU fast' if bi_ % 2 == 1 else 'GRU cuDNN'; m.gru_fast = (bi_ % 2 == 1)           # --ab_gru: the speech-area GRU alternates (fast kernels / cuDNN) instead of the pipes kernels
            else: _ab_impl = a.ab_a if bi_ % 2 == 0 else a.fast_impl; _pfab.IMPL[0] = _ab_impl
        if a.cache_cap_gb > 0 and dev == 'cuda' and it % 8 == 0 and torch.cuda.memory_reserved() > a.cache_cap_gb * 1e9: torch.cuda.empty_cache()      # batches of changing length leave cached blocks of odd sizes: keep the reserved memory under the card's real capacity (Windows pages the rest out = very slow)
        if a.bench and it == 3: tb = time.monotonic()
        if a.bench and it == 3 + a.bench:
            print(f"BENCH bs {a.bs} amp {a.amp} ckpt {a.ckpt}: {(time.monotonic() - tb) / a.bench:.2f} s per step" + (f" | GPU memory peak allocated {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, reserved {torch.cuda.memory_reserved() / 1e9:.2f} GB, device in use {(torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 1e9:.2f} of {torch.cuda.mem_get_info()[1] / 1e9:.2f} GB" if dev == "cuda" else ""), flush=True); return
        import math
        dec = (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, done_share())))) if a.lr_decay else 1.0     # cosine to 5% of the learning rate
        if RECIPE is not None and "lr_mult" in RECIPE: dec *= max(0.0, min(3.0, float(RECIPE["lr_mult"](min(1.0, done_share())))))
        for g in opt.param_groups: g["lr"] = a.lr * min(1, it / 50) * dec * g.get("mult", 1.0) * (a.rl_lr_mult if a.rl_only else 1.0)
        if a.rl_only:                                                       # NO practice with answers: it speaks, hears only right or wrong, and adjusts
            rmean, rexact = rl_update(m, items, sil, dev, a, opt, scaler, (torch.float16 if a.amp16 else torch.bfloat16), ema, params, it); m.train()
            if a.keep > 0:
                if it0_keep is None:
                    nk_ = [(p_, w_) for (n_, p_), w_ in zip(m.named_parameters(), w0_) if p_.requires_grad and not isfast_(n_)]; it0_keep = ([p_ for p_, _ in nk_], [w_ for _, w_ in nk_])
                with torch.no_grad(): torch._foreach_lerp_(it0_keep[0], it0_keep[1], min(1.0, a.keep * opt.param_groups[0]["lr"] / a.lr))
            rl_seen = rl_seen if it > 1 else [0.0, 0.0, 0.0, 0]; rl_seen = [rl_seen[0] + rmean, rl_seen[1] + rexact, rl_seen[2] + rl_update.mixed, rl_seen[3] + 1]
            if it == 1 or it % 20 == 0:
                if dev == "cuda": print(f"   RL memory: peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, reserved {torch.cuda.memory_reserved() / 1e9:.2f} GB", flush=True)
                print(f"RL update {it:5d}: right {rl_seen[1] / rl_seen[3]:.3f} | questions where the tries differed {rl_seen[2] / rl_seen[3]:.3f} | credited letters per try {getattr(rl_update, "cred", 0.0):.1f} | reward mode {a.rl_reward} [{(time.monotonic() - t0) / 60:.1f} min]", flush=True); rl_seen = [0.0, 0.0, 0.0, 0]
            continue
        prof = None
        if a.bench and a.prof and it == a.prof_at:
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if dev == 'cuda' else [])); prof.__enter__()
        tA = time.monotonic()
        if bq is not None:
            item_ = bq.get()
            if isinstance(item_, Exception): raise item_
            (M, FB, TG, wins), pre = item_
        else: M, FB, TG, wins = get_batch(); pre = None
        M, FB, TG = M.to(dev, non_blocking=True), FB.to(dev, non_blocking=True), TG.to(dev, non_blocking=True)
        if a.bench and dev == 'cuda': torch.cuda.synchronize()
        tB = time.monotonic()
        if a.self_fb > 0:                                                   # it hears what IT said for some letters (share ramps up over the first half of the run)
            share_ = a.self_fb * min(1.0, 2 * done_share())
            with torch.no_grad(), torch.autocast(device_type=dev, dtype=(torch.float16 if a.amp16 else torch.bfloat16), enabled=((a.amp or a.amp16) and dev == 'cuda')):
                FB = own_letters(FB, TG, m(M, FB)[0].argmax(-1), share_, S)
        listen_ = getattr(m, "listen", None)
        if listen_ is not None:
            look_ = pre.pop("look") if (pre is not None and "look" in pre) else _look_rows(wins, TG.shape[1])
            listen_.guide = tuple(x_.to(dev) for x_ in look_)
            if RECALL is not None and getattr(listen_, "recall", False): listen_.rguide = tuple(x_.to(dev) for x_ in _recall_rows(wins, TG.shape[1]))
        with torch.autocast(device_type=dev, dtype=(torch.float16 if a.amp16 else torch.bfloat16), enabled=((a.amp or a.amp16) and dev == 'cuda')):   # half-precision maths on the GPU: ~2x faster
            outs = m(M, FB)
        logits, hear = outs[0].float(), outs[1].float(); aux = outs[2].float() if (a.aux_w > 0 and len(outs) > 2) else None; kd = outs[-1].float() if (a.kind_w > 0 and len(outs) > 2) else None; (torch.cuda.synchronize() if (dev == 'cuda' and a.bench) else None); tC = time.monotonic()
        ops_loss = torch.zeros((), device=dev); opsg_loss = torch.zeros((), device=dev); look_loss = torch.zeros((), device=dev)
        if listen_ is not None: look_loss = listen_.guide_loss; listen_.guide = None
        rlook_loss = torch.zeros((), device=dev)
        if listen_ is not None and getattr(listen_, "rguide", None) is not None: rlook_loss = listen_.rguide_loss; listen_.rguide = None
        if pre is not None:                                                 # layout-dependent parts were prepared in the data thread; this is all GPU tensor maths
            pre_d = fastloss.to_device(pre, dev); ce, ctc, aux_loss, kind_loss = fastloss.compute(logits, hear, aux, kd, TG, pre_d, a, w)
            if (a.ops_w > 0 or a.opsg_w > 0) and "ops" in pre_d and len(pre_d["ops"][0]):
                ib_, it2_, ia_, ibb_ = pre_d["ops"]
                if a.ops_w > 0 and getattr(m, "_ops", None) is not None: o_ = m._ops.float()[ib_, it2_]; ops_loss = F.cross_entropy(o_[:, :21], ia_) + F.cross_entropy(o_[:, 21:], ibb_)
                if a.opsg_w > 0 and getattr(m, "_ops_g", None) is not None: o_ = m._ops_g.float()[ib_, it2_]; opsg_loss = F.cross_entropy(o_[:, :21], ia_) + F.cross_entropy(o_[:, 21:], ibb_)
        else:
            if a.first_w != 1.0 or a.surprise_w > 0 or a.reply_quiet != 1.0 or (RECIPE is not None and "token_weights" in RECIPE):
                tw = torch.ones(TG.shape, device=dev)
                if RECIPE is not None and "token_weights" in RECIPE:             # the recipe's own per-token loss weights
                    w_ = RECIPE["token_weights"](TG.detach().cpu(), wins, S, LATENCY, QUIET).to(dev).float()
                    if w_.shape != TG.shape or not bool(torch.isfinite(w_).all()): raise ValueError("recipe token_weights() returned a bad shape / non-finite values")
                    tw = tw * w_.clamp(0.0, 50.0)
                if a.reply_quiet != 1.0:                                        # the STOP / continue decisions: quiet moments INSIDE a reply (between letters, right after the last one) count more (they carry only quiet_w of a letter otherwise)
                    for b, ws in enumerate(wins):
                        for (p0, pend, rend, reply, say) in ws:
                            lo_, hi_ = pend + LATENCY, min(pend + LATENCY + len(reply) * S + 6, TG.shape[1]); sl = tw[b, lo_:hi_]; sl[TG[b, lo_:hi_] == QUIET] = a.reply_quiet
                for b, ws in enumerate(wins):                                   # the first two letters of a reply carry the DECISION: weight them up
                    for (p0, pend, rend, reply, say) in ws:
                        for i in range(min(2, len(reply))): s0 = pend + LATENCY + i * S; tw[b, s0:s0 + S] = a.first_w
                ct = F.cross_entropy(logits.reshape(-1, 257), TG.reshape(-1), weight=w, ignore_index=-100, reduction="none")
                if a.surprise_w > 0:                                            # 'feeling' of being wrong: exchanges it got badly wrong (surprise) are learnt from harder
                    ctd = ct.detach().view(TG.shape); sv = []
                    for b, ws in enumerate(wins):
                        for (p0, pend, rend, reply, say) in ws:
                            seg = ctd[b, pend + LATENCY:rend]; sv.append((b, pend, rend, float(seg.mean()) if len(seg) else 0.0))
                    ms = sum(x[3] for x in sv) / max(1, len(sv)) + 1e-6
                    for b, pend, rend, v in sv: tw[b, pend:rend] *= max(0.3, 1 + a.surprise_w * (min(v / ms, 4.0) - 1))
                ce = (ct * tw.reshape(-1)).sum() / ((w[TG.clamp(min=0).reshape(-1)] * (TG.reshape(-1) >= 0)) * tw.reshape(-1)).sum()
            else: ce = F.cross_entropy(logits.reshape(-1, 257), TG.reshape(-1), weight=w, ignore_index=-100)
            aux_loss = torch.zeros((), device=dev)
            if aux is not None and a.aux_w > 0:                                 # which ANSWER is this question?  read in the quiet moments just before it starts to answer
                rows, tg2 = [], []
                for b, ws in enumerate(wins):
                    for (p0, pend, rend, reply, say) in ws:
                        if reply in ans and not (a.aux_skip_chain and COT_MAP and _is_chain(reply)):
                            for t_ in range(pend + max(1, LATENCY - 6), min((rend - 4) if a.aux_span == 'full' else (pend + LATENCY), aux.shape[1])): rows.append((b, t_)); tg2.append(ans[reply])
                if rows:
                    ix = torch.tensor(rows, device=dev); aux_loss = F.cross_entropy(aux[ix[:, 0], ix[:, 1]], torch.tensor(tg2, device=dev))
            # hearing aid: CTC over each question window (+ a short tail)
            lp = F.log_softmax(hear, -1); segs, tg, il, tl = [], [], [], []
            for b, ws in enumerate(wins):
                for (p0, pend, _, _, say) in ws:
                    e = min(pend + 40, lp.shape[1]); segs.append(lp[b, p0:e]); il.append(e - p0)
                    y = torch.tensor(list(say.encode("latin1")) or [32]); tg.append(y); tl.append(len(y))
            L = max(il); seg = torch.stack([F.pad(s, (0, 0, 0, L - len(s))) for s in segs], 1)
            ctc = F.ctc_loss(seg, torch.cat(tg).to(dev), torch.tensor(il), torch.tensor(tl), blank=256, zero_infinity=True)
            kind_loss = torch.zeros((), device=dev)
            if kd is not None:                                                  # what KIND of question is it?  same quiet moments just before it answers
                rows, tg3 = [], []
                for b, ws in enumerate(wins):
                    for (p0, pend, rend, reply, say) in ws:
                        if say in KMAP:
                            for t_ in range(pend + max(1, LATENCY - 6), min((rend - 4) if a.aux_span == 'full' else (pend + LATENCY), kd.shape[1])): rows.append((b, t_)); tg3.append(KINDS.index(KMAP[say]))
                if rows:
                    ix = torch.tensor(rows, device=dev); kind_loss = F.cross_entropy(kd[ix[:, 0], ix[:, 1]], torch.tensor(tg3, device=dev))
        if pre is None and (a.ops_w > 0 or a.opsg_w > 0) and OPS_MAP:
            ib_, it2_, ia_, ibb_ = [x.to(dev) for x in _ops_rows(wins, TG.shape[1], a)]
            if len(ib_) and a.ops_w > 0 and getattr(m, "_ops", None) is not None: o_ = m._ops.float()[ib_, it2_]; ops_loss = F.cross_entropy(o_[:, :21], ia_) + F.cross_entropy(o_[:, 21:], ibb_)
            if len(ib_) and a.opsg_w > 0 and getattr(m, "_ops_g", None) is not None: o_ = m._ops_g.float()[ib_, it2_]; opsg_loss = F.cross_entropy(o_[:, :21], ia_) + F.cross_entropy(o_[:, 21:], ibb_)
        pred_loss = m.hear_area.pred_loss if (a.predict_w > 0 and getattr(m, "hear_area", None) is not None) else torch.zeros((), device=dev)
        speak_loss = torch.zeros((), device=dev); rt_loss = torch.zeros((), device=dev)
        if a.talk and a.speak_w > 0 and SPEAK and getattr(m, "_gm", None) is not None:
            SG_ = torch.zeros(TG.shape[0], TG.shape[1], 40, device=dev); SM_ = torch.zeros(TG.shape[0], TG.shape[1], device=dev); AM_ = torch.zeros(TG.shape[0], TG.shape[1], dtype=torch.bool, device=dev)
            for b_, ws_ in enumerate(wins):
                for (p0_, pend_, rend_, reply_, say_) in ws_:
                    if reply_ in SPEAK:
                        r_ = SPEAK[reply_]; s0_ = pend_ + LATENCY; n_ = min(len(r_), TG.shape[1] - s0_)
                        if n_ > 0: SG_[b_, s0_:s0_ + n_] = r_[:n_].to(dev); SM_[b_, s0_:s0_ + n_] = 1.0; AM_[b_, s0_:min(TG.shape[1], s0_ + len(reply_) * S + S + 2)] = True
            if float(SM_.sum()) > 0:
                if a.talk_vq and float(m.t_code_ready) == 0: init_code_(m, a.talk_vq, dev)
                if a.speak_detach: m._gm = m._gm.detach(); m._tf = m._tf.detach()
                if a.talk_vq:
                    with torch.no_grad(): tq_ = torch.cdist(SG_.reshape(-1, 40), m.t_code).argmin(1).view(SG_.shape[:2]); SG_q = m.t_code[tq_]
                else: SG_q = SG_
                prev_ = torch.cat([torch.zeros_like(SG_q[:, :1]), SG_q[:, :-1]], 1)
                if a.speak_ss > 0:                                           # it hears ITS OWN last frame instead of the true one for this share of the frames (so it learns to carry on from its own sound, not only from a perfect copy)
                    with torch.no_grad(): own_ = m.talk_forward(prev_); own_ = (m.t_code[own_.argmax(-1)] if a.talk_vq else own_); own_ = torch.cat([torch.zeros_like(own_[:, :1]), own_[:, :-1]], 1)
                    prev_ = torch.where(torch.rand(prev_.shape[0], prev_.shape[1], 1, device=dev) < a.speak_ss, own_, prev_)
                if a.speak_pdrop > 0: prev_ = prev_ * (torch.rand(prev_.shape[0], prev_.shape[1], 1, device=dev) >= a.speak_pdrop).float()     # sometimes it does NOT hear its last frame at all: it must say the reply from what it means, not copy the sound it just made
                if a.speak_pnoise > 0: prev_ = prev_ + a.speak_pnoise * torch.randn_like(prev_)                                                  # ... or hears it blurred
                m._amask = AM_
                pm_ = m.talk_forward(prev_)
                if a.talk_vq: speak_loss = (F.cross_entropy(pm_.reshape(-1, pm_.shape[-1]).float(), tq_.reshape(-1), reduction='none').view(SM_.shape) * SM_).sum() / SM_.sum()
                else: speak_loss = ((pm_ - SG_).abs().mean(-1) * SM_).sum() / SM_.sum()
                if a.speak_rt > 0:                                       # ROUND TRIP: the model's own hearing reads the sound the head just made; the CTC error flows back into the head (and the ear)
                    M2_ = torch.where(SM_[..., None] > 0, pm_.to(M.dtype), M)
                    with torch.autocast(device_type=dev, dtype=(torch.float16 if a.amp16 else torch.bfloat16), enabled=((a.amp or a.amp16) and dev == 'cuda')):
                        fl_ = [(q_, q_.requires_grad) for q_ in m.parameters()] if a.speak_rt_frozen else []
                        for q_, _ in fl_: q_.requires_grad_(False)                    # the error reaches ONLY the talking head (through the ear and the core), no weights of the ear/core move from this loss
                        hl_ = m(M2_, torch.full_like(FB, NONE))[1].float()
                        for q_, r_ in fl_: q_.requires_grad_(r_)
                    lp_ = F.log_softmax(hl_, -1); sg_, tg_, il_, tl_ = [], [], [], []
                    for b_, ws_ in enumerate(wins):
                        for (p0_, pend_, rend_, reply_, say_) in ws_:
                            if reply_ in SPEAK and len(reply_) > 0:
                                s0_ = pend_ + LATENCY; n_ = min(len(SPEAK[reply_]), TG.shape[1] - s0_)
                                if n_ > 0: sg_.append(lp_[b_, s0_:s0_ + n_]); il_.append(n_); y_ = torch.tensor(list(reply_.encode("latin1"))); tg_.append(y_); tl_.append(len(y_))
                    if sg_:
                        L_ = max(il_); seg_ = torch.stack([F.pad(x_, (0, 0, 0, L_ - len(x_))) for x_ in sg_], 1)
                        rt_loss = F.ctc_loss(seg_, torch.cat(tg_).to(dev), torch.tensor(il_), torch.tensor(tl_), blank=256, zero_infinity=True)
                        if it % 25 == 0: print(f"   round-trip ctc {float(rt_loss):.3f}", flush=True)
                if it % 25 == 0: print(f"   talk-l1 {float(speak_loss):.3f} (reply frames {int(SM_.sum())})", flush=True)
        loss = a.speak_rt * rt_loss + a.speak_w * speak_loss + a.predict_w * pred_loss + ce + a.ctc_w * ctc + a.aux_w * aux_loss + a.kind_w * kind_loss + a.ops_w * ops_loss + a.opsg_w * opsg_loss + 0.3 * look_loss + 0.3 * rlook_loss; (torch.cuda.synchronize() if (dev == 'cuda' and a.bench) else None); tD = time.monotonic()
        if pre is None and not bool(torch.isfinite(loss)):
            bad_run += 1
            if bad_run > 30: print("FITNESS exact 0.0000 match 0.0000 fit 0.0000 (diverged)", flush=True); return
            opt.zero_grad(); continue
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); gn_ = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if pre is not None and not scaler.is_enabled() and not bool(torch.isfinite(gn_)):      # (no GPU scaler: check here)
            bad_run += 1
            if bad_run > 30: print("FITNESS exact 0.0000 match 0.0000 fit 0.0000 (diverged)", flush=True); return
            opt.zero_grad(); continue
        bad_run = 0
        if a.grad_check > 0:                                                # --grad_check N: name the weights whose learning signal is not a finite number, for N steps
            a.grad_check -= 1; bad_ = [n_ for n_, p_ in m.named_parameters() if p_.grad is not None and not bool(torch.isfinite(p_.grad).all())]
            print(f"GRADCHECK: scale {scaler.get_scale():.3g} | grad norm {float(gn_):.3g} | non-finite in {len(bad_)} tensors: {bad_[:8]}", flush=True)
        s0_ = scaler.get_scale() if (a.amp16 and scaler.is_enabled()) else 0.0
        scaler.step(opt); scaler.update()
        if a.keep > 0:
            if it0_keep is None:
                nk_ = [(p_, w_) for (n_, p_), w_ in zip(m.named_parameters(), w0_) if not (isfast_(n_))]; it0_keep = ([p_ for p_, _ in nk_], [w_ for _, w_ in nk_])
                print(f"KEEPING what the start model knows: {len(it0_keep[0])} of {len(params)} tensors are pulled back by {a.keep:g} per step", flush=True)
            with torch.no_grad():
                k_ = a.keep * opt.param_groups[0]["lr"] / a.lr
                if a.keep_imp and keep_imp_ is None and it >= a.keep_imp:      # how much each connection MATTERS: the size of its learning signal so far
                    imp_ = [opt.state[p_]["exp_avg_sq"].sqrt() if "exp_avg_sq" in opt.state.get(p_, {}) else torch.zeros_like(p_) for p_ in it0_keep[0]];      # (no learning signal: never moves anyway)
                    mean_ = sum(float(i_.sum()) for i_ in imp_) / max(1, sum(i_.numel() for i_ in imp_))
                    keep_imp_ = [(i_ / max(mean_, 1e-30)).clamp(max=10.0) for i_ in imp_]
                    print(f"KEEPING by importance from step {it}: share of connections held more than twice the average {sum(int((i_ > 2).sum()) for i_ in keep_imp_) / max(1, sum(i_.numel() for i_ in keep_imp_)):.1%}", flush=True)
                if keep_imp_ is None: torch._foreach_lerp_(it0_keep[0], it0_keep[1], min(1.0, k_))
                else: torch._foreach_lerp_(it0_keep[0], it0_keep[1], [(i_ * k_).clamp(max=1.0) for i_ in keep_imp_])      # (fades with the learning rate, or the pull would undo the run at its end)
        if s0_:                                                             # half precision: a step with a broken gradient is SILENTLY skipped - count them
            amp_tried[0] += 1; amp_tried[1] += int(scaler.get_scale() < s0_)
            if amp_tried[0] % 200 == 0: print(f"AMP: {amp_tried[1]} of {amp_tried[0]} steps skipped (broken gradient)", flush=True)
            if amp_tried[0] == 200 and amp_tried[1] > 100: print("TRAINING NOT HAPPENING: most steps are skipped - stopping. FITNESS exact 0.0000 match 0.0000 fit 0.0000", flush=True); return
        if ema is not None:
            d_ = min(a.ema, (1 + it) / (10 + it)); torch._foreach_mul_(ema, d_); torch._foreach_add_(ema, [q.detach() for q in params], alpha=1 - d_)
        (torch.cuda.synchronize() if (dev == 'cuda' and a.bench) else None); tE = time.monotonic()
        if prof is not None:
            prof.__exit__(None, None, None)
            print(prof.key_averages().table(sort_by=('cuda_time_total' if dev == 'cuda' else 'cpu_time_total'), row_limit=25), flush=True)
            try:                                                                  # compact list: device time of each KERNEL (not the nested autograd ranges), longest first
                rows_ = [(e_.key, getattr(e_, 'self_device_time_total', getattr(e_, 'self_cuda_time_total', 0)) / 1000.0, e_.count) for e_ in prof.key_averages()]
                rows_ = sorted([r_ for r_ in rows_ if r_[1] > 0], key=lambda r_: -r_[1]); tot_ = sum(r_[1] for r_ in rows_)
                print(f"KERNELS of this step (sum {tot_:.1f} ms):", flush=True)
                for k_, ms_, n_ in rows_[:40]: print(f"   {ms_:8.2f} ms  x{n_:<5d} {k_[:110]}", flush=True)
            except Exception as ex_: print(f"(kernel list failed: {ex_})", flush=True)
            try:                                                                  # where is the GPU IDLE inside the step?  (timeline of the device kernels: gaps between consecutive kernels)
                import tempfile, json as json_
                tf_ = os.path.join(tempfile.gettempdir(), "prof_trace.json"); prof.export_chrome_trace(tf_)
                ev_ = [e_ for e_ in json_.load(open(tf_))["traceEvents"] if e_.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e_]; os.remove(tf_)
                ev_.sort(key=lambda e_: e_["ts"]); t0_ = ev_[0]["ts"]; cur_end = ev_[0]["ts"] + ev_[0]["dur"]; gaps_ = []; busy_ = 0.0; seg_start = ev_[0]["ts"]
                for p_, q_ in zip(ev_, ev_[1:]):
                    cur_end = max(cur_end, p_["ts"] + p_["dur"])
                    if q_["ts"] > cur_end: gaps_.append((q_["ts"] - cur_end, cur_end - t0_, p_["name"][:48], q_["name"][:48])); busy_ += cur_end - seg_start; seg_start = q_["ts"]; cur_end = q_["ts"]
                cur_end = max(cur_end, ev_[-1]["ts"] + ev_[-1]["dur"]); busy_ += cur_end - seg_start; win_ = cur_end - t0_
                big_ = sum(g_[0] for g_ in gaps_ if g_[0] >= 200); mid_ = sum(g_[0] for g_ in gaps_ if 30 <= g_[0] < 200); small_ = sum(g_[0] for g_ in gaps_ if g_[0] < 30)
                print(f"GPU TIMELINE: window {win_/1000:.1f} ms, kernels busy {busy_/1000:.1f} ms, idle {(win_-busy_)/1000:.1f} ms in {len(gaps_)} gaps (>=200us: {big_/1000:.1f} ms, 30-200us: {mid_/1000:.1f} ms, <30us: {small_/1000:.1f} ms)", flush=True)
                for g_ in sorted(gaps_, key=lambda g_: -g_[0])[:22]: print(f"   gap {g_[0]/1000:7.2f} ms at {g_[1]/1000:7.1f} ms   after {g_[2]}  -> before {g_[3]}", flush=True)
            except Exception as ex_: print(f"(timeline failed: {ex_!r})", flush=True)
        if a.bench and it >= 3: print(f"   step {it}: building the batch {tB - tA:.2f} s | brain forward {tC - tB:.2f} s | losses (incl. hearing CTC) {tD - tC:.2f} s | backward+update {tE - tD:.2f} s | frames {M.shape[1]}", flush=True)
        if a.rl_w > 0 and it % a.rl_every == 0 and it > a.rl_start:         # a trial-and-error update on the model's own free-running replies
            rmean, rexact = rl_update(m, items, sil, dev, a, opt, scaler, (torch.float16 if a.amp16 else torch.bfloat16), ema, params, it); m.train()
            if (it // a.rl_every) % 5 == 0: print(f"   RL it {it}: mean reward {rmean:.3f}, exact {rexact:.2f} (on its OWN free-running replies, sampled)", flush=True)
        if pre is not None and scaler.is_enabled() and it % 25 == 0 and not math.isfinite(ce.item()):     # the GPU skips non-finite steps by itself; here we only notice a run that has gone bad for good
            bad_run += 1
            if bad_run > 8: print("FITNESS exact 0.0000 match 0.0000 fit 0.0000 (diverged)", flush=True); return
        if it % 25 == 0: print(f"it {it:5d} speak-ce {ce.item():.3f} hear-ctc {ctc.item():.3f}" + (f" answer-ce {aux_loss.item():.3f}" if a.aux_w > 0 else "") + (f" kind-ce {kind_loss.item():.3f}" if a.kind_w > 0 else "") + (f" ops-ce {ops_loss.item():.3f}" if a.ops_w > 0 else "") + (f" opsg-ce {opsg_loss.item():.3f}" if a.opsg_w > 0 else "") + (f" look {look_loss.item():.3f}" if a.listen else "") + (f" recall-look {rlook_loss.item():.3f}" if a.recall_mem else "") + (f" next-sound {pred_loss.item():.3f}" if a.predict_w > 0 else "") + f" [{(time.monotonic()-t0)/60:.1f} min]", flush=True)
        if it % 200 == 0 and dev == 'cuda' and not a.bench: print("   gpu (temp C, SM clock now/max, power, throttle mask):", _gpu_stats(), flush=True)
        if a.probe_every and it % a.probe_every == 0 and a.aux_w + a.kind_w > 0:
            t1, t5, na, kacc, nk = probe_understanding(m, test, ans, KMAP, sil, dev, amp=("16" if a.amp16 else a.amp)); m.train()
            print(f"   probe it {it}: unseen answer top-1 {t1:.3f} top-5 {t5:.3f} (n={na}) | kind {kacc:.3f} (n={nk}) [{(time.monotonic()-t0)/60:.1f} min]", flush=True)
        if it % a.eval_every == 0:
            if ema is not None: bk = [q.detach().clone() for q in params]; [q.data.copy_(e_) for q, e_ in zip(params, ema)]          # judge and save the smoothed weights
            torch.save(dict(model=m.state_dict(), stats=st, cfg=cfg), a.out)
            for name, its in (("trained renderings", items), ("NEW rendering", test)):
                ex, sim, eg = evaluate(m, its, sil.to(dev), n=a.eval_n, eyes=(dict(items=[], p=0.0) if EYES else None))
                print(f"   free-running stream, {name}: exact {ex:.2f} sim {sim:.2f}   e.g. {eg}", flush=True)
                if name == "NEW rendering" and sim > best: best = sim; torch.save(dict(model=m.state_dict(), stats=st, cfg=cfg), a.out + ".best")
            if EYES:                                                        # can it answer about a picture?  trained wordings vs wordings never heard, on scenes never drawn before
                for name, ey in (("EYES trained wordings", ey_tr), ("EYES UNSEEN wordings", ey_un)):
                    ex, sim, eg = evaluate(m, [], sil.to(dev), n=a.eval_n, eyes=ey); print(f"   free-running stream, {name}: exact {ex:.2f} sim {sim:.2f}   e.g. {eg}", flush=True)
            if ema is not None: [q.data.copy_(b_) for q, b_ in zip(params, bk)]
    if ema is not None: [q.data.copy_(e_) for q, e_ in zip(params, ema)]
    ch_ = sorted(float((p_.detach().float() - w_.float()).norm() / w_.float().norm()) for p_, w_ in zip(params, w0_) if float(w_.float().norm()) > 0); med_ = ch_[len(ch_) // 2] if ch_ else 0.0
    print(f"LEARNED: the saved weights differ from the start by {med_:.2%} (median over tensors)" + ("   *** WARNING: THE MODEL DID NOT CHANGE - this run taught it nothing ***" if med_ < 0.002 else ""), flush=True)
    torch.save(dict(model=m.state_dict(), stats=st, cfg=cfg), a.out); print("done", flush=True)
    if _os.path.isfile(auto): _os.remove(auto)
    if a.final_eval:                                                        # the number the genetic algorithm reads
        t_ = time.monotonic(); ex_, sim_ = fitness_eval(m, test, sil.to(dev), dev, reps=a.final_eval)
        print(f"FITNESS exact {ex_:.4f} match {sim_:.4f} fit {ex_ + 0.25 * sim_:.4f}  ({a.final_eval} reps over {len(test)} unseen phrasings, {time.monotonic() - t_:.0f}s)", flush=True)
        if COT_MAP and CHAIN[0]: print(f"   counting answers among them: {CHAIN[0]} | final answer right {CHAIN[1] / CHAIN[0]:.3f} | whole chain right {CHAIN[2] / CHAIN[0]:.3f}", flush=True)
        sub_ = random.Random(11).sample(items, min(80, len(items))); ex2_, sim2_ = fitness_eval(m, sub_, sil.to(dev), dev, reps=2)
        print(f"TRAINED phrasings (sample of what it practised): exact {ex2_:.4f} match {sim2_:.4f}  (n={len(sub_)} x 2)", flush=True)
        for pth_ in [x_ for x_ in (a.math_test or "").split(",") if x_]:
            its_ = load_items_norm(pth_, ["v0"], a.stride, st); ex2_, sim2_ = fitness_eval(m, its_, sil.to(dev), dev, reps=1)
            print(f"MATH {pth_}: exact {ex2_:.4f} match {sim2_:.4f}  (n={len(its_)})" + (f" | counting answers {CHAIN[0]}: final answer right {CHAIN[1] / max(CHAIN[0], 1):.3f}, whole chain right {CHAIN[2] / max(CHAIN[0], 1):.3f}" if COT_MAP else ""), flush=True)
        if a.recall_test:
            its_ = load_items_norm(a.recall_test, ["v0"], a.stride, st); ex2_, sim2_ = fitness_eval(m, its_, sil.to(dev), dev, reps=1, group=2, skip=("okay",))
            print(f"RECALL (asked about something said in an EARLIER turn): exact {ex2_:.4f} match {sim2_:.4f}  (n={len(its_) // 2})", flush=True)
        if PICK is not None:
            for task_ in ("last", "number"):
                sub_ = pick_testset(sil[0].cpu(), test, task_); ex2_, sim2_ = fitness_eval(m, sub_, sil.to(dev), dev, reps=1); print(f"PICK {task_} word of an unseen sentence: exact {ex2_:.4f} match {sim2_:.4f}  (n={len(sub_)})", flush=True)
        if ECHO is not None:
            es_ = echo_testset(sil[0].cpu()); s0_ = sil.to(dev)
            for nm_, sub_ in (("single words", es_[:120]), ("word pairs", es_[120:])):
                ex2_, sim2_ = fitness_eval(m, sub_, s0_, dev, reps=1); print(f"ECHO {nm_}: exact {ex2_:.4f} match {sim2_:.4f}  (held-out rendering, n={len(sub_)})", flush=True)
            if ECHO.get("nat_test"):
                sub_ = natural_testset(); ex2_, sim2_ = fitness_eval(m, sub_, s0_, dev, reps=1); print(f"ECHO natural speech: exact {ex2_:.4f} match {sim2_:.4f}  (held-out rendering, n={len(sub_)})", flush=True)


@torch.no_grad()
def probe_understanding(m, items, ans, kmap, sil, dev, n=60, k=3, amp=False):
    """Seconds, not an hour: does the net UNDERSTAND unseen questions?  Teacher-forced pass over fixed unseen streams; reads the answer classifier / kind classifier in the quiet moments just before it answers."""
    rng = random.Random(11); ss = [make_stream(items, sil[0].cpu()[None], k, rng) for _ in range(max(1, n // k))]
    T = max(len(x[0]) for x in ss); w0 = ss[0][0].shape[1]
    M = torch.stack([torch.cat([x[0], torch.zeros(T - len(x[0]), w0)]) for x in ss]).to(dev); FB = torch.stack([torch.cat([x[1], torch.full((T - len(x[1]),), NONE)]) for x in ss]).to(dev)
    with torch.autocast(device_type=dev, dtype=torch.float16 if amp == "16" else torch.bfloat16, enabled=bool(amp) and dev == "cuda"): outs = m(M, FB)
    a1 = a5 = na = kh = nk = 0; has_aux = getattr(m, "aux", None) is not None; has_kind = getattr(m, "kind", None) is not None and len(KINDS) > 0
    ai = 2 if has_aux else None; ki = len(outs) - 1 if has_kind else None
    for b, x in enumerate(ss):
        for (p0, pend, rend, reply, say) in x[3]:
            lo, hi = pend + max(1, LATENCY - 6), min(pend + LATENCY, T)
            if has_aux and reply in ans:
                top = outs[ai][b, lo:hi].float().softmax(-1).mean(0).topk(5).indices.tolist(); na += 1; a1 += int(ans[reply] == top[0]); a5 += int(ans[reply] in top)
            if has_kind and say in kmap:
                nk += 1; kh += int(KINDS[int(outs[ki][b, lo:hi].float().softmax(-1).mean(0).argmax())] == kmap[say])
    return (a1 / max(na, 1), a5 / max(na, 1), na, kh / max(nk, 1), nk)


def rl_update(m, items, sil, dev, a, opt, scaler, amp_dtype, ema, params, it):
    """REWARD-DRIVEN TRIAL AND ERROR (the 'brain-like' learning signal): the model free-runs on fresh streams, SPEAKING sampled letters that it hears back (no teacher),
    each exchange gets ONE scalar reward (how close its reply was, +1 if exactly right), and the network is nudged toward the moments that beat the average
    (REINFORCE with a baseline) - the same way a reward signal (dopamine) shapes behaviour, and it practises exactly what teacher forcing never does: running on its own words."""
    B = a.rl_bs; K = max(1, a.rl_tries); Q = max(1, B // K); B = Q * K           # Q questions, each tried K times
    if a.rl_memory:                                                             # conversations with earlier turns (two facts, a changed fact): where it has the skill but often misses
        p_was = RECALL["p"]; RECALL["p"] = 1.0
    def one():                                                                  # with --rl_only a conversation longer than the fixed shape is drawn again (the odd long one filled the card)
        for _ in range(20):
            got_ = make_stream(items, sil[0].cpu()[None], a.k, random, splice=bool(a.rl_memory), eyes=(dict(items=[], p=0.0) if EYES else None))
            if not a.rl_only or len(got_[0]) <= 640: break
        return got_
    ss = [one() for _ in range(Q)]
    if a.rl_memory: RECALL["p"] = p_was
    ss = [x for x in ss for _ in range(K)]                                      # the same sound K times: what differs between the tries is only what it chose to say
    T = max(len(x[0]) for x in ss); w0 = ss[0][0].shape[1]
    if a.rl_only: T = max(640, (T + 127) // 128 * 128)                          # the same shape every update: nothing is allocated anew on a small card
    padm = lambda n: torch.cat([sil[0].cpu()[None].expand(n, -1), torch.zeros(n, w0 - sil.shape[1])], 1) if w0 > sil.shape[1] else sil[0].cpu()[None].expand(n, -1)
    M = torch.stack([torch.cat([x[0], padm(T - len(x[0]))]) for x in ss]).to(dev); wins = [x[3] for x in ss]
    m.eval(); acts = torch.zeros(B, T, dtype=torch.long, device=dev); FBs = torch.full((B, T), NONE, dtype=torch.long, device=dev)
    said = [[] for _ in range(B)]; fb_c = [NONE] * B; fb_left = [0] * B; prev = [QUIET] * B
    with torch.no_grad():
        x, h = m.zero_state(B, M)
        for t in range(T):
            fbv = torch.tensor([fb_c[b] if fb_left[b] > 0 else NONE for b in range(B)], device=dev); fb_left = [v - 1 for v in fb_left]; FBs[:, t] = fbv
            x, h = m.step(x, h, M[:, t], fbv)
            lg_ = m.speak_logits(x).float()
            if a.rl_only:                                                      # explore WHAT it says, not whether: it decides to speak as usual; at the START of each letter it draws which letter, and holds it
                if t == 0: top_prev = torch.full((B,), QUIET, device=dev); held = torch.full((B,), QUIET, device=dev); ONSET = torch.zeros(B, T, dtype=torch.bool, device=dev)
                top = lg_.argmax(1); new = (top != QUIET) & (top != top_prev); top_prev = top
                draw = torch.distributions.Categorical(logits=lg_[:, :256] / a.rl_temp).sample()
                held = torch.where(new, draw, held); act = torch.where(top == QUIET, torch.full_like(held, QUIET), held); ONSET[:, t] = new
            else: act = torch.distributions.Categorical(logits=lg_ / a.rl_temp).sample()
            acts[:, t] = act
            for b, c in enumerate(act.tolist()):
                if c != QUIET and c != prev[b]: said[b].append((t, chr(c))); fb_c[b], fb_left[b] = c, S
                prev[b] = c
    rewards, exch, keys = [], [], []
    for b in range(B):
        for n_, (p0, pend, rend, reply, say) in enumerate(wins[b]):
            if a.rl_memory and reply == "okay": continue                        # being told something is not a question
            got = "".join(c for t_, c in said[b] if pend <= t_ < rend); right = got == reply
            r = (1.0 if right else 0.0) if a.rl_reward != "graded" else difflib.SequenceMatcher(None, got, reply).ratio() + (1.0 if right else 0.0)
            rewards.append(r); exch.append((b, pend, rend, right)); keys.append((b // K, n_))
    if a.rl_reward == "shuffled":                                              # CONTROL: the same verdicts handed out at random - a reward that carries no information
        perm = random.sample(range(len(rewards)), len(rewards)); rewards = [rewards[i] for i in perm]
    R = torch.tensor(rewards)
    if K > 1:                                                                  # better or worse than the OTHER tries at this same question (a songbird's prediction error)
        groups = {}
        for i, k_ in enumerate(keys): groups.setdefault(k_, []).append(i)
        adv = torch.zeros_like(R); mixed = 0
        for g_ in groups.values():
            tot = R[g_].sum(); adv[g_] = R[g_] - (tot - R[g_]) / max(1, len(g_) - 1); mixed += int(bool((R[g_] != R[g_][0]).any()))
        rl_update.mixed = mixed / max(1, len(groups))
    else: adv = (R - R.mean()) / (R.std() + 0.1); rl_update.mixed = 1.0
    m.train()
    with torch.autocast(device_type=dev, dtype=amp_dtype, enabled=((a.amp or a.amp16) and dev == "cuda")): outs = m(M, FBs)
    if a.rl_only: lp = F.log_softmax(outs[0][..., :256].float(), -1).gather(-1, acts.clamp(max=255)[..., None])[..., 0]      # which letter, given that it speaks
    else: lp = F.log_softmax(outs[0].float(), -1).gather(-1, acts[..., None])[..., 0]
    loss = 0.0
    credit = None
    if a.rl_only and a.rl_variable:                                            # credit only the letters where the tries at this question DIFFER (the rest is the same in every try and says nothing about the verdict)
        seq = [[(t_, c_) for t_, c_ in said[b] if pend <= t_ < rend] for (b, pend, rend, ok) in exch]
        groups_ = {}
        for i, k_ in enumerate(keys): groups_.setdefault(k_, []).append(i)
        credit = [[] for _ in exch]
        for g_ in groups_.values():
            for i in g_: credit[i] = [seq[i][j][0] for j in range(len(seq[i])) if len({(seq[h][j][1] if j < len(seq[h]) else None) for h in g_}) > 1]
        rl_update.cred = sum(len(c_) for c_ in credit) / max(1, len(credit))
    for ei, ((b, pend, rend, ok), ad) in enumerate(zip(exch, adv.tolist())):
        lo, hi = max(0, pend + LATENCY - 2), min(rend, T)
        if credit is not None:
            if credit[ei] and ad != 0.0: loss = loss - ad * lp[b][torch.tensor([min(t_, T - 1) for t_ in credit[ei]], device=lp.device)].mean()
        elif a.rl_only:                                                  # credit only the moments where a letter was CHOSEN
            on = ONSET[b, lo:hi]
            if hi > lo and bool(on.any()): loss = loss - ad * lp[b, lo:hi][on].mean()
        elif hi > lo: loss = loss - ad * lp[b, lo:hi].mean()
    loss = a.rl_w * loss / max(len(exch), 1)
    if not torch.is_tensor(loss): return float(R.mean()), sum(e[3] for e in exch) / max(len(exch), 1)      # nothing was chosen anywhere: nothing to learn from
    opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    if not bool(torch.isfinite(gn)):                                             # one broken learning signal would turn every weight into not-a-number: skip this update
        opt.zero_grad(); scaler.update(); rl_update.skipped = getattr(rl_update, "skipped", 0) + 1
        print(f"   RL: update skipped, its learning signal was not a finite number ({rl_update.skipped} so far)", flush=True)
        return float(R.mean()), sum(e[3] for e in exch) / max(len(exch), 1)
    scaler.step(opt); scaler.update()
    if ema is not None:
        d_ = min(a.ema, (1 + it) / (10 + it)); torch._foreach_mul_(ema, d_); torch._foreach_add_(ema, [q.detach() for q in params], alpha=1 - d_)
    return float(R.mean()), sum(e[3] for e in exch) / max(len(exch), 1)


@torch.no_grad()
def evaluate(m, items, sil, n=12, k=3, eyes=None):
    """Run streams with NO teacher: it hears the questions and its OWN speech; collect what it says after each question."""
    m.eval(); dev = sil.device; rng = random.Random(7); ex = 0; sims = []; eg = ""
    for _ in range(n // k):
        mel, _, _, wins = make_stream(items, sil[0].cpu()[None], k, rng, eyes=eyes, splice=False)
        said = run_live(m, mel.to(dev), sil)
        for (p0, pend, rend, reply, _) in wins:
            got = "".join(c for t, c in said if pend <= t < rend)
            ex += got == reply; sims.append(difflib.SequenceMatcher(None, got, reply).ratio())
            if len(eg) < 110: eg += f"{reply!r}->{got!r} "
    m.train()
    return ex / max(len(sims), 1), sum(sims) / max(len(sims), 1), eg


@torch.no_grad()
def run_live(m, mel, sil, x=None, h=None):
    """Free running over a stream of frames: returns [(moment, letter)] it said.  Its own letters are fed back for S moments."""
    m.begin()
    if x is None: x, h = m.zero_state(1, mel)
    said, fb_left, fb_c, prev = [], 0, NONE, QUIET
    for t in range(mel.shape[0]):
        fb = torch.full((1,), fb_c if fb_left > 0 else NONE, device=mel.device); fb_left -= 1
        x, h = m.step(x, h, mel[t][None], fb)
        c = int(m.speak_logits(x).argmax(1))
        if c != QUIET and c != prev:                                       # a letter starts (onset) -> it is said once
            said.append((t, chr(c))); fb_c, fb_left = c, S
        prev = c
    return said


# ---------------------------------------------------------------- step 3: trial-and-error learning while it runs
@torch.no_grad()
def run_free_batch(m, M):
    """Free running for a batch of streams at once (B,T,40) -> per stream [(moment, letter)].  Same rules as run_live."""
    B, T, _ = M.shape; dev = M.device
    m.begin(); x, h = m.zero_state(B, M)
    fb_c = torch.full((B,), NONE, device=dev, dtype=torch.long); fb_left = torch.zeros(B, dtype=torch.long, device=dev)
    prev = torch.full((B,), QUIET, device=dev, dtype=torch.long); said = [[] for _ in range(B)]
    for t in range(T):
        fb = torch.where(fb_left > 0, fb_c, torch.full_like(fb_c, NONE)); fb_left -= 1
        x, h = m.step(x, h, M[:, t], fb)
        c = m.speak_logits(x).argmax(1)
        onset = (c != QUIET) & (c != prev)
        for b in onset.nonzero().flatten().tolist(): said[b].append((t, chr(int(c[b]))))
        fb_c = torch.where(onset, c, fb_c); fb_left = torch.where(onset, torch.full_like(fb_left, S), fb_left); prev = c
    return said


def reward(m, streams, dev):
    """How well it answers when nobody is teaching: mean letter-match of what it says after each question."""
    T = max(len(s[0]) for s in streams); sil = m.silence.detach().cpu()
    M = torch.stack([torch.cat([s[0], sil.expand(T - len(s[0]), -1)]) for s in streams]).to(dev)
    said = run_free_batch(m, M); sims = []
    for b, s in enumerate(streams):
        for (p0, pend, rend, reply, _) in s[3]:
            got = "".join(c for t, c in said[b] if pend <= t < rend); sims.append(difflib.SequenceMatcher(None, got, reply).ratio())
    return sum(sims) / len(sims)


def perturb(a):
    """Trial and error, as the user designed it: give it prompts; jitter a few random connections slightly; if it now answers better, keep the change,
    otherwise undo it.  No gradients at all."""
    torch.set_num_threads(a.threads); random.seed(1); torch.manual_seed(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.init, map_location="cpu"); cfg = dict(ck["cfg"], spont=a.spont); st = ck["stats"]
    m = build(cfg); m.load_state_dict(ck["model"]); m.to(dev).eval()
    sil = ((st["floor"] - st["mean"]) / st["std"]); m.silence.copy_(sil.to(dev))
    items, _ = load_items(a.data, a.voice.split(",")); test, _ = load_items(a.data, ["dfast"])
    params = [p for n, p in m.named_parameters() if p.numel() > 1]
    t0 = time.monotonic(); it = acc = 0; hist = []
    rg = random.Random(99); guard_streams = [make_stream(items, sil[None], a.k, rg) for _ in range(a.guard_streams)]
    guard_best = reward(m, guard_streams, dev); guard_state = {k: v.clone() for k, v in m.state_dict().items()}
    print(f"trial-and-error from {a.init}: sigma {a.sigma}, {a.frac:.3%} of connections per try, {a.streams} streams per judgement, keep only if > +{a.margin};"
          f" guard set {a.guard_streams} streams = {guard_best:.3f}", flush=True)
    while time.monotonic() - t0 < a.minutes * 60:
        it += 1
        streams = [make_stream(items, sil[None], a.k) for _ in range(a.streams)]
        base = reward(m, streams, dev)
        saved = []
        with torch.no_grad():
            for p in params:
                mask = (torch.rand_like(p) < a.frac).float()
                if mask.sum() == 0: continue
                d = a.sigma * p.detach().std().clamp(min=1e-3) * torch.randn_like(p) * mask
                p.add_(d); saved.append((p, d))
        new = reward(m, streams, dev)
        if new > base + a.margin: acc += 1                                  # clearly better: keep the change
        else:
            with torch.no_grad():
                for p, d in saved: p.sub_(d)                                 # not clearly better: undo
        hist.append(max(new, base) if new > base + a.margin else base)
        if it % a.guard_every == 0:                                         # guard against luck: check on a larger fixed set; roll back if it got worse
            g = reward(m, guard_streams, dev)
            if g < guard_best - 0.005:
                m.load_state_dict(guard_state); print(f"   guard: {g:.3f} < {guard_best:.3f} -> rolled back", flush=True)
            else:
                guard_best, guard_state = g, {k: v.clone() for k, v in m.state_dict().items()}; print(f"   guard: {g:.3f} (kept)", flush=True)
        if it % 10 == 0:
            print(f"try {it:5d} kept {acc}/{it}  answer quality (letter match) recent {sum(hist[-10:]) / 10:.3f}  [{(time.monotonic()-t0)/60:.1f} min]", flush=True)
        if it % a.eval_every == 0:
            torch.save(dict(model=m.state_dict(), stats=st, cfg=cfg), a.out)
            for name, its in (("train-speed", items), ("held-out speed", test)):
                ex, sim, eg = evaluate(m, its, m.silence.detach()[None], n=12)
                print(f"   free-running stream, {name}: exact {ex:.2f} sim {sim:.2f}   e.g. {eg}", flush=True)
    torch.save(dict(model=m.state_dict(), stats=st, cfg=cfg), a.out); print("done", flush=True)


if __name__ == "__main__":
    import sys, os as _o
    _pl = _o.path.join(_o.path.expanduser("~"), "ctm_work", "pylibs")
    if _o.path.isdir(_pl) and _pl not in sys.path: sys.path.append(_pl)                        # libraries installed by `pipinstall` (appended, so torch itself is never shadowed)
    if len(sys.argv) > 1 and sys.argv[1] == "pipinstall":                # user-authorised installs on the laptop: a short whitelist, into ~/ctm_work/pylibs (the laptop's own torch is never touched)
        import subprocess, os as _os
        ok_pk = {"triton-windows", "triton", "ninja", "numba", "cupy-cuda12x", "setuptools", "wheel", "nvidia-cuda-nvcc-cu12", "nvidia-cuda-runtime-cu12", "nvidia-cuda-cupti-cu12", "pybind11"}
        want = [p_ for p_ in sys.argv[2:] if not p_.startswith("--")]; bad = [p_ for p_ in want if p_.split("==")[0].split("<")[0].split(">")[0] not in ok_pk]
        if bad: print("not on the whitelist:", bad); sys.exit(2)
        tgt = _os.path.join(_os.path.expanduser("~"), "ctm_work", "pylibs"); _os.makedirs(tgt, exist_ok=True)
        r_ = subprocess.run([sys.executable, "-m", "pip", "install", "--no-input", "--target", tgt, "--upgrade", "--no-deps" if "--no-deps" in sys.argv else "--upgrade"] + want, capture_output=True, text=True)
        print(r_.stdout[-3000:], r_.stderr[-1500:]); print("pipinstall exit code", r_.returncode); sys.exit(r_.returncode)
    if len(sys.argv) > 1 and sys.argv[1] == "grugraph":                 # speech-area GRU as CUDA-graph replays: check + time
        import gru_graph; gru_graph.selftest(); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "speedlab":                  # small GPU timing experiments
        import speedlab; speedlab.main(); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "lossverify":                # the fast loss construction against the original code
        import fastloss; fastloss.verify(); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "pgg":                       # the CUDA-graph GRU against the ordinary one on a real batch
        import pipes_fast; pipes_fast.selftest_gg(sys.argv[2] if len(sys.argv) > 2 else "out/motor256b.pt", sys.argv[3] if len(sys.argv) > 3 else "data_p16r.pt"); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "pwst":                      # weight gradients from every Nth moment: speed + how close the gradients stay (real batches)
        import pipes_fast; pipes_fast.selftest_wst(sys.argv[2] if len(sys.argv) > 2 else "out/motor256b.pt", sys.argv[3] if len(sys.argv) > 3 else "data_p16r.pt"); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "pv4":                       # kernels v4 (time chunks) against the production kernels: same numbers? how much faster? (training shape, random data)
        import pipes_fast4                                               # pv4 [wst] [rounds] [variants: 2,5-8-x,5-16-FASTSIG ...] [heat seconds]
        pipes_fast4.bench(wst=int(sys.argv[2]) if len(sys.argv) > 2 else 4, rounds=int(sys.argv[3]) if len(sys.argv) > 3 else 10,
                          variants=pipes_fast4.parse_variants(sys.argv[4]) if len(sys.argv) > 4 else None, heat=float(sys.argv[5]) if len(sys.argv) > 5 else 0); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "fmamicro":                  # FFMA throughput of one SM: constant-bank / register / shared-memory weight operand
        import fma_micro; fma_micro.run(); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "grufast":                   # the tensor-core GRU step kernels against cuDNN: numbers + timing  (grufast [H ...])
        import gru_fast; gru_fast.selftest(tuple(int(x_) for x_ in sys.argv[2:]) or (256, 512, 1024)); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "grumicro":                  # microseconds per step of the GRU step kernels, variants interleaved (grumicro [H])
        import gru_fast; gru_fast.microbench(int(sys.argv[2]) if len(sys.argv) > 2 else 1024); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "pprof5":                    # clock64 phases of the v5 kernels: pprof5 [wst] [flags joined by .] [version 5|4]
        import pipes_fast4
        pipes_fast4.profile(wst=int(sys.argv[2]) if len(sys.argv) > 2 else 4, flags=" ".join(sys.argv[3].split(".")) if len(sys.argv) > 3 and sys.argv[3] != "x" else "", ver=int(sys.argv[4]) if len(sys.argv) > 4 else 5, T=int(sys.argv[5]) if len(sys.argv) > 5 else 512, reps=int(sys.argv[6]) if len(sys.argv) > 6 else 3); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "pv4real":                   # the same on a real batch of the real model: loss + every gradient with kernels v2 and v4, time per training step
        import pipes_fast4; pipes_fast4.real_check(sys.argv[2] if len(sys.argv) > 2 else "out/q2T4m.pt", sys.argv[3] if len(sys.argv) > 3 else "data_p17r.pt", **({"variants": tuple((v_[1], v_[2], v_[3]) for v_ in pipes_fast4.parse_variants(sys.argv[4]))} if len(sys.argv) > 4 else {})); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "pprof":                     # cycles per moment spent in each phase of the production pipes kernels (clock64 instrumentation), training shape
        import pipes_fast; pipes_fast.profile_v2(wst=int(sys.argv[2]) if len(sys.argv) > 2 else 4); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "pfast":                     # check + time the fast pipes core (pipes_fast.py) on this GPU
        import pipes_fast; pipes_fast.selftest(sys.argv[2] if len(sys.argv) > 2 else None); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "whyoff":                    # read-only: why did this machine stop?  (Windows boot / shutdown / sleep / update events of the last 2 days)
        import subprocess
        ps = r"""'last boot: ' + (Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString('yyyy-MM-dd HH:mm:ss'); $s=(Get-Date).AddDays(-2)
Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=$s; Id=19,41,42,43,107,1074,6005,6006,6008} -ErrorAction SilentlyContinue | Sort-Object TimeCreated | Select-Object -Last 60 | ForEach-Object { $m = (($_.Message -split [char]10)[0]).Trim(); '{0:yyyy-MM-dd HH:mm:ss}  {1}  id {2}  {3}' -f $_.TimeCreated, ($_.ProviderName -replace 'Microsoft-Windows-',''), $_.Id, $m.Substring(0, [Math]::Min(230, $m.Length)) }"""
        r_ = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, errors="replace"); print(r_.stdout, r_.stderr[-600:]); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "killstray":                 # stop orphaned training subprocesses left by a killed evolve job
        import subprocess
        ps = "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'stream.py' -and $_.CommandLine -match '--recipe' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; \"killed $($_.ProcessId)\" }"
        r_ = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True); print(r_.stdout or "no stray processes", r_.stderr[-300:]); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "caprof":                    # profile the persistent CA kernels
        import ca_persistent; ca_persistent.profile(); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "catest":                    # GPU self-test of the persistent CA kernel
        import ca_persistent; ca_persistent.selftest(); sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "envcheck":                  # what can this machine do?  (custom GPU kernels need a compiler or Triton)
        import shutil, platform
        print("python", platform.python_version(), platform.platform()); print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0); print("gpu", p.name, "| SMs", p.multi_processor_count, "| capability", p.major, p.minor, "| memory GB", round(p.total_memory / 1e9, 1), "| shared mem per block KB", getattr(p, "shared_memory_per_block", "?") and round(getattr(p, "shared_memory_per_block", 0) / 1024), "| L2 MB", round(getattr(p, "L2_cache_size", 0) / 2**20, 1))
        for tool in ("nvcc", "cl", "ninja", "gcc", "nvidia-smi"): print(tool, "->", shutil.which(tool))
        for mod in ("triton", "numba", "cupy", "torch._inductor"):
            try: __import__(mod); print(mod, "importable")
            except Exception as e_: print(mod, "NOT importable:", str(e_)[:60])
        try:
            from torch.utils import cpp_extension as ce; print("cuda_home:", ce.CUDA_HOME)
        except Exception as e_: print("cpp_extension:", str(e_)[:80])
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "evolve":                    # genetic algorithm over training recipes, run ON THE LAPTOP (see evolve.py)
        import evolve; evolve.main(sys.argv[2:]); sys.exit(0)
    if sys.argv[1] == "train":
        ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--data", default="data_p13.pt"); ap.add_argument("--voice", default="d0,dslow"); ap.add_argument("--test_voice", default="dfast"); ap.add_argument("--test_data", default=None)
        ap.add_argument("--init", default=None); ap.add_argument("--minutes", type=float, default=60); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--k", type=int, default=3)
        ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--eval_every", type=int, default=200)
        ap.add_argument("--ca_g", type=int, default=12); ap.add_argument("--ca_c", type=int, default=8); ap.add_argument("--ca_hex", action="store_true")
        ap.add_argument("--omp_spin", action="store_true", help="keep the OpenMP busy-wait of the old runs (default now: OMP_WAIT_POLICY=PASSIVE, KMP_BLOCKTIME=0 so that idle worker threads sleep)"); ap.add_argument("--ab_a", type=int, default=2, help="with --bench_ab: the kernel version that alternates with --fast_impl (default 2 = production v2)"); ap.add_argument("--prof_at", type=int, default=4, help="with --bench --prof: the step that is profiled"); ap.add_argument("--gru_timing", action="store_true", help="print the time of the fast-GRU kernels inside the real step"); ap.add_argument("--ab_gru", action="store_true", help="with --bench_ab: alternate the speech-area GRU (gru_fast / cuDNN) block by block"); ap.add_argument("--spont", type=float, default=0.0); ap.add_argument("--stretch", type=float, default=0.0); ap.add_argument("--latency", type=int, default=24); ap.add_argument("--amp", action="store_true"); ap.add_argument("--ca_k", type=int, default=5); ap.add_argument("--ca_sep", action="store_true"); ap.add_argument("--bench", type=int, default=0, help="time this many steps, print seconds per step, exit"); ap.add_argument("--fast_gru", action="store_true", help="train the speech-area GRU with the tensor-core step kernels of gru_fast.py instead of cuDNN"); ap.add_argument("--bench_ab", type=int, default=0, help="A/B inside ONE run: blocks of this many steps alternate between the production kernels (v2) and --fast_impl, 10 blocks, seconds per step of every block"); ap.add_argument("--bench_data", type=int, default=0, help="time this many batches of the data pipeline alone (batch + loss layout + pinning), print, exit"); ap.add_argument("--init_hear", default=None); ap.add_argument("--init_lang", default=None); ap.add_argument("--slow", type=int, default=0, help="make this many signal channels SLOW (time constant ~40 moments): working memory that holds the whole question"); ap.add_argument("--quiet_w", type=float, default=0.2); ap.add_argument("--ctc_w", type=float, default=0.5)
        ap.add_argument("--recall_switch", type=float, default=0.0, help="fraction of --minutes after which the memory practice switches to --recall_p_end / --recall_multi_end (dose first, then a plain mix, in ONE run); 0 = never")
        ap.add_argument("--recall_p_end", type=float, default=-1.0); ap.add_argument("--recall_multi_end", type=float, default=-1.0)
        ap.add_argument("--pipe_noise", default="", help="pipes: analog-hardware training noise 'mm,droop,state' e.g. 0.05,0.005,0.03 (weight mismatch, valve leak, state noise); slow path, training only")
        ap.add_argument("--prune", type=int, default=0, help="train with this PERCENT of every big weight tensor held at zero (magnitude mask from the init weights)")
        ap.add_argument("--axis_taper", type=int, default=0, help="fade the off-axis pipe taps to zero over this many steps (then cut them)")
        ap.add_argument("--bwd_hw", default="", help="sigma,bits: noisy/low-bit backward pass, e.g. 0.1,6")
        ap.add_argument("--axis_fold", type=int, default=0, help="with --axis_only: fold the off-axis taps into the centre tap instead of just cutting them")
        ap.add_argument("--talk", type=int, default=0, help="TALKING head: hidden size of the recurrent speech-sound head (0 = off); needs --motor")
        ap.add_argument("--speak_w", type=float, default=0.3, help="weight of the sound-of-the-reply loss")
        ap.add_argument("--speak_mels", default="speech_out/reply_mels.pt", help="reply text -> Piper log-mel (build_reply_mels.py)")
        ap.add_argument("--speak_ss", type=float, default=0.0, help="share of frames where the talking head hears its OWN previous frame (scheduled sampling)")
        ap.add_argument("--speak_pdrop", type=float, default=0.0, help="share of frames where the talking head is given NO previous frame")
        ap.add_argument("--speak_pnoise", type=float, default=0.0, help="noise added to the previous frame the talking head hears")
        ap.add_argument("--talk_att", type=int, default=0, help="1: the talking head attends over the letters it writes (the speech outlasts the letters)")
        ap.add_argument("--speak_rt", type=float, default=0.0, help="weight of the ROUND-TRIP loss: the model's own ear reads the sound the talking head makes (CTC against the reply text), error flows back into the head")
        ap.add_argument("--speak_rt_frozen", type=int, default=0, help="1: the round-trip loss trains only the talking head (ear/core weights frozen for that pass)")
        ap.add_argument("--talk_vq", type=int, default=0, help="K>0: the talking head CHOOSES one of K sound shapes (k-means codebook of the Piper frames, cross-entropy) instead of regressing the mel")
        ap.add_argument("--speak_detach", type=int, default=0, help="1: the sound loss trains only the talking head (the rest of the brain is untouched)")
        ap.add_argument("--axis_only", action="store_true", help="pipes: only the 6 face neighbours + the cell itself (hardware-friendly)")
        ap.add_argument("--place", action="store_true", help="pipes: PER-PLACE valve and inflow gain (every cell its own, starting at zero = as before); PyTorch path only (no --fast_core); not with --grow"); ap.add_argument("--topdown", type=int, default=0, help="pipes: TOP-DOWN FEEDBACK through a bottleneck of this many units (e.g. 128): what the top layer held one chunk (--pipe_chunk moments) ago flows back onto the ear face; starts at zero, so a warm-started brain behaves as before; runs on the PyTorch path (no --fast_core)"); ap.add_argument("--td_fast", action="store_true", help="with --topdown: the feedback path learns 5x faster (the first test did this and lost ordinary ability)"); ap.add_argument("--max_steps", type=int, default=0, help="stop after this many steps instead of after --minutes, so runs compare at equal practice even when the GPU is slow"); ap.add_argument("--self_fb", type=float, default=0.0, help="share of reply letters whose echo is the model's OWN choice instead of the correct letter (ramped over the first half of the run)"); ap.add_argument("--seed", type=int, default=0, help="training seed (data order, noise)"); ap.add_argument("--data2", default=None, help="an extra practice dataset added to --data (normalised with the main statistics)"); ap.add_argument("--data2_tags", default="v0,v1"); ap.add_argument("--data2_n", type=int, default=0, help="use at most this many of its utterances"); ap.add_argument("--math_test", default=None, help="comma list of extra test datasets; their exact-match is printed at the end"); ap.add_argument("--gpu_skip", action="store_true", help="with --fast_loss: let the GPU skip a non-finite step by itself (no per-step synchronisation)"); ap.add_argument("--fast_loss", action="store_true", help="prepare batches + loss layout in a data thread and compute the losses without GPU round trips (same maths, fastloss.py)"); ap.add_argument("--fast_core", action="store_true", help="pipes: run the core as persistent GPU kernels (much faster, same maths)"); ap.add_argument("--cot", default=None, help="cot_map.json: arithmetic answers are spoken as a count (sums count up, take-aways count down); scoring = last word"); ap.add_argument("--ops_map", default=None, help="cot_ops.json (build_cot_map.py): prompt -> [first number, second number]"); ap.add_argument("--grow_motor", type=int, default=0, help="the checkpoint given by --init has a speech area (GRU) of this many units (e.g. 256): carry it over into the wider one given by --motor (e.g. 512) without changing what it does"); ap.add_argument("--grow_grid", type=int, default=0, help="the checkpoint given by --init was trained on a grid of this size (e.g. 8): carry it over into the bigger grid given by --ca_g (e.g. 10)"); ap.add_argument("--ops_short", action="store_true", help="read the operand aids only in the quiet moments right before the answer, not through the whole reply (needed with --corrupt_p: later in the reply the state follows what was SAID)"); ap.add_argument("--corrupt_p", type=float, default=0.0, help="share of restated-problem chains whose WORKING follows another problem that it (apparently) said: the restatement target stays what was heard, the feedback and the working belong to a different problem of the same restatement length (needs the tally4 chains) - the working can then only be computed from the words just said"); ap.add_argument("--opsg_w", type=float, default=0.0, help="weight of the same operand aid read from the SPEECH AREA's hidden state (it must hold both numbers of the question itself)"); ap.add_argument("--ops_w", type=float, default=0.0, help="weight of the OPERAND training aid: from the quiet moments before it answers, read which two numbers the question contains (21-way each)"); ap.add_argument("--aux_skip_chain", action="store_true", help="the answer-identity aid is not trained on counting/tally chains (it would only teach it to look the combination up instead of computing)"); ap.add_argument("--gru_graph", action="store_true", help="speech area: run its GRU as CUDA-graph replays (one launch instead of ~3000; same maths)"); ap.add_argument("--fast_impl", type=int, default=2, help="fast core: which kernel version (2 = proven, 3 = software-pipelined loads, 4 = v2 kernels in time chunks (--pchunk), 5 = v4 + weights as kernel parameters, same maths)"); ap.add_argument("--pchunk", type=int, default=8, help="fast core v4: moments per kernel launch (layers run chunk by chunk so the activations stay in the L2 cache)"); ap.add_argument("--pmath", default="", help="fast core v4/v5 kernels: FASTSIG (fast sigmoid) | FASTMATH (fast sigmoid + exp-form tanh)"); ap.add_argument("--t_cap", type=int, default=0, help="cut/pad every training batch to exactly this many moments (e.g. 512 with --stride 2): saves the ~20%% of the work spent padding to the longest stream, one fixed tensor shape"); ap.add_argument("--cache_cap_gb", type=float, default=0.0, help="release cached GPU memory whenever more than this many GB is reserved (0 = never); e.g. 4.6 on a 6 GB card"); ap.add_argument("--wgrad_stride", type=int, default=1, help="fast core (v2): pipes weight gradients from every Nth moment only (each stream its own phase, scaled up); 1 = exact; activation gradients and all other weights stay exact"); ap.add_argument("--amin", type=float, default=0.05, help="fast core: smallest valve inside the recurrence (0.05 = as the PyTorch path)"); ap.add_argument("--motor", type=int, default=0, help="pipes: size of a recurrent SPEECH AREA between the brain and the mouth (0 = none)"); ap.add_argument("--inner", action="store_true", help="INNER EAR: the speech area also reads the hearing head's own letter guesses"); ap.add_argument("--area", action="store_true", help="HEARING AREA: a recurrent helper for the hearing head (hear_area.py)"); ap.add_argument("--area_h", type=int, default=384, help="hearing area: width of its recurrent layers"); ap.add_argument("--area_l", type=int, default=2, help="hearing area: number of recurrent layers"); ap.add_argument("--recall", default=None, help="data_recall.pt: two-turn practice (told something, asked later)"); ap.add_argument("--recall_p", type=float, default=0.15, help="share of training streams that hold such a conversation"); ap.add_argument("--recall_mem", action="store_true", help="RECALL MEMORY: the speech area can also look back at EARLIER turns (needs --listen/--look2)"); ap.add_argument("--grad_check", type=int, default=0, help="for the first N steps print which weights get a non-finite gradient"); ap.add_argument("--recall_update", type=float, default=0.0, help="share of memory practice where a fact is told, then told again with another value"); ap.add_argument("--rl_only", action="store_true", help="learn ONLY from reward on its own free-running replies (no practice with answers); only the speech area, memory look and mouth change"); ap.add_argument("--rl_tries", type=int, default=1, help="each question is tried this many times; a try is compared with the other tries at it"); ap.add_argument("--rl_reward", default="graded", choices=["graded", "good_no", "shuffled"], help="graded: closeness to the right reply; good_no: 1 right, 0 wrong; shuffled: good_no verdicts handed out at random (control)"); ap.add_argument("--rl_variable", action="store_true", help="with --rl_only: only the letters that differ between the tries at a question are credited with the verdict"); ap.add_argument("--rl_memory", action="store_true", help="reward practice on conversations that need earlier turns"); ap.add_argument("--rl_lr_mult", type=float, default=1.0, help="with --rl_only: learning rate times this"); ap.add_argument("--recall_first", type=float, default=0.5, help="of the two-fact practice: how often the OLDER fact is the one asked about"); ap.add_argument("--recall_update_mix", type=float, default=0.0, help="with --recall_update: share of changed facts that also have another thing mentioned after or between (the newest sentence is then not always the answer)"); ap.add_argument("--recall_recency", action="store_true", help="the recall memory knows how many sentences ago each moment was heard"); ap.add_argument("--keep_imp", type=int, default=0, help="with --keep: from this step on, each connection is pulled back in proportion to how much it matters (its learning signal so far; average stays --keep)"); ap.add_argument("--keep", type=float, default=0.0, help="share of the way every connection is pulled back to its STARTING value after each step (protects what the starting model knows; parts new in this run are left free)"); ap.add_argument("--recall_multi", type=float, default=0.0, help="share of memory practice with TWO facts told before the question"); ap.add_argument("--recall_match", action="store_true", help="with --recall_mem: SENTENCE CUE with built-in matching - the sentence just heard calls up the stored sentence that overlaps it"); ap.add_argument("--recall_episode", action="store_true", help="with --recall_mem: SENTENCE CUE - recall also matches the whole sentence a sound came from against the sentence just heard"); ap.add_argument("--recall_wide", action="store_true", help="with --recall_mem: a second, several-head reader of earlier turns using the within-turn keys and values"); ap.add_argument("--recall_gate", action="store_true", help="with --recall_mem: the speech area can shut retrieval off"); ap.add_argument("--recall_test", default=None, help="data_recall_test.pt: scored at the end"); ap.add_argument("--predict_w", type=float, default=0.0, help="NEXT-SOUND practice: weight of the hearing area guessing the sound 60 and 160 ms ahead (needs --area); 0 = off"); ap.add_argument("--look2", action="store_true", help="listening memory with a SECOND look (find a clue, then look next to it)"); ap.add_argument("--listen", action="store_true", help="LISTENING MEMORY: the speech area can look back at what it heard since it last spoke (listen_mem.py)"); ap.add_argument("--hear_at", type=int, default=-1, help="pipes: the hearing aid reads after this layer (default: the middle one)"); ap.add_argument("--grow", action="store_true", help="pipes: --init has FEWER channels; embed it in the bigger brain unchanged"); ap.add_argument("--n_items", type=int, default=0, help="train on only N phrasings (capacity test); 0 = all"); ap.add_argument("--autosave_min", type=float, default=3.0, help="every N minutes save weights+optimiser locally; the same command run again resumes (0 = off)"); ap.add_argument("--echo", default=None, help="data_wordbank.pt: WORD SCHOOL, practise 'say <words>' -> the words (and print an echo test at the end)"); ap.add_argument("--echo_p", type=float, default=0.0, help="share of exchanges that are echo exercises"); ap.add_argument("--echo_n", type=int, default=2, help="up to this many words per echo exercise"); ap.add_argument("--echo_natural", default=None, help="data_say.pt: naturally spoken 'say <word>' phrases"); ap.add_argument("--echo_nat_p", type=float, default=0.5, help="share of single-word echo exercises that use the natural phrase"); ap.add_argument("--pick", default=None, help="data_cue.pt: practise saying one word of a heard sentence (cue 'last' or 'number')"); ap.add_argument("--pick_p", type=float, default=0.0, help="share of exchanges that are picking exercises"); ap.add_argument("--echo_vocab", type=int, default=0, help="practise only the first N words (numbers first, then commonest); 0 = all"); ap.add_argument("--ckpt", action="store_true"); ap.add_argument("--pipe_rates", default=None, help="per-layer update period, e.g. 1,1,2,2,4,4 (slow floors on top)"); ap.add_argument("--pipe_spatial", type=int, default=1, help="only every Nth layer has neighbour pipes"); ap.add_argument("--gap_scale", type=float, default=1.0, help="scale the silent gaps between exchanges"); ap.add_argument("--eval_n", type=int, default=12); ap.add_argument("--ca_persist", action="store_true", help="CA core: the persistent-kernel (physical) version, see ca_persistent.py"); ap.add_argument("--ca_slow", action="store_true", help="CA core: use the original unfused time loop (for A/B timing)"); ap.add_argument("--rl_w", type=float, default=0.0, help="reward-driven trial-and-error learning on its own free-running replies (REINFORCE); 0 = off"); ap.add_argument("--rl_every", type=int, default=6); ap.add_argument("--rl_bs", type=int, default=8); ap.add_argument("--rl_temp", type=float, default=1.2); ap.add_argument("--rl_start", type=int, default=100); ap.add_argument("--recipe", default=None, help="python file with PARAMS and optional hooks lr_mult / token_weights / augment (see load_recipe)"); ap.add_argument("--final_eval", type=int, default=0, help="at the end, judge on ALL unseen phrasings with this many seeded repeats and print FITNESS"); ap.add_argument("--splice", default=None, help="data_wordbank.pt: ALSO train on questions spliced together from recorded words (words + grammar instead of whole phrases)"); ap.add_argument("--splice_pool", default="splice_pool.json"); ap.add_argument("--splice_p", type=float, default=0.4); ap.add_argument("--reply_quiet", type=float, default=1.0, help="extra weight on the quiet moments inside a reply (stop-here / continue decisions); 5 = as heavy as a letter"); ap.add_argument("--aux_span", default="pre", choices=["pre", "full"], help="when the answer/kind classifiers are trained: only in the quiet moments before it answers (pre) or ALL the way through the reply (full: it must keep the intended answer in mind while speaking)"); ap.add_argument("--probe_every", type=int, default=0, help="every N steps: quick teacher-forced UNDERSTANDING probe on the unseen set (answer-classifier top-1/5, question-kind accuracy)"); ap.add_argument("--amp16", action="store_true", help="fp16 autocast + loss scaling (for GPUs without fast bf16, e.g. Kaggle T4)"); ap.add_argument("--eyes", default=None, help="data_eyes.pt: ALSO train on picture questions (scenes drawn fresh, 16x16 RGB into the eyes face)"); ap.add_argument("--eyes_p", type=float, default=0.4, help="share of exchanges that are picture questions"); ap.add_argument("--fb_noise", type=float, default=0.0, help="chance that the letter it hears itself say is a random wrong one (noisy teacher forcing)"); ap.add_argument("--surprise_w", type=float, default=0.0, help="learn harder from exchanges it got badly wrong (a feeling of surprise); 0 = off, 1 = proportional"); ap.add_argument("--kind_w", type=float, default=0.0, help="weight of the question-KIND classifier (greeting/name/sum/...) read before it answers"); ap.add_argument("--kind_mod", default="chat_synth16", help="module with kind_of(): prompt -> kind"); ap.add_argument("--aux_w", type=float, default=0.0, help="weight of the answer-identity classifier read just before it answers (training aid)"); ap.add_argument("--first_w", type=float, default=1.0, help="extra weight on the first two letters of every reply"); ap.add_argument("--specaug", action="store_true"); ap.add_argument("--lr_decay", action="store_true", help="cosine decay of the learning rate over --minutes"); ap.add_argument("--ema", type=float, default=0.0, help="keep a smoothed copy of the weights (e.g. 0.998) and use it for evals/saves"); ap.add_argument("--cudnn_bench", action="store_true"); ap.add_argument("--pad_to", type=int, default=0, help="pad every batch to a multiple of this many moments"); ap.add_argument("--stride", type=int, default=1, help="sound frames per moment (2 = 20 ms moments: half the compute)"); ap.add_argument("--out", default="pilot/st1.pt"); ap.add_argument("--core", default="ca", choices=["ca", "ctm", "ca4", "ca2", "cai", "two", "pipe"]); ap.add_argument("--pipe_l", type=int, default=6); ap.add_argument("--pipe_sep", action="store_true"); ap.add_argument("--pipe_dbl", action="store_true"); ap.add_argument("--pipe_scan", default="log"); ap.add_argument("--pipe_mouth", default="mean", choices=["mean", "face", "upper"]); ap.add_argument("--pipe_dw", default="conv", choices=["conv", "shift", "axes", "z2d"]); ap.add_argument("--prof", action="store_true", help="with --bench: GPU profile of one step, top operations"); ap.add_argument("--pipe_chunk", type=int, default=64); ap.add_argument("--ca_gh", type=int, default=10); ap.add_argument("--ca_w", type=int, default=6)
        train(ap.parse_args())
    elif sys.argv[1] == "perturb":
        ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--data", default="data_p13.pt"); ap.add_argument("--voice", default="d0,dslow")
        ap.add_argument("--init", required=True); ap.add_argument("--minutes", type=float, default=60); ap.add_argument("--k", type=int, default=3); ap.add_argument("--streams", type=int, default=8)
        ap.add_argument("--sigma", type=float, default=0.05); ap.add_argument("--margin", type=float, default=0.01); ap.add_argument("--guard_every", type=int, default=25); ap.add_argument("--guard_streams", type=int, default=24); ap.add_argument("--frac", type=float, default=0.01); ap.add_argument("--spont", type=float, default=0.0)
        ap.add_argument("--threads", type=int, default=4); ap.add_argument("--eval_every", type=int, default=50); ap.add_argument("--out", default="pilot/sp_te.pt")
        perturb(ap.parse_args())
    elif sys.argv[1] == "eval":
        ck = torch.load(sys.argv[2], map_location="cpu"); cfg = ck["cfg"]
        m = build(cfg); m.load_state_dict(ck["model"]); st = ck["stats"]
        sil = ((st["floor"] - st["mean"]) / st["std"])[None]; m.silence.copy_(sil[0])
        for tags in (["d0"], ["dfast"]):
            its, _ = load_items("data_p13.pt", tags); print(tags, evaluate(m, its, sil, n=30))


