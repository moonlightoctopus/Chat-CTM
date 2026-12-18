"""Cellular-automaton core: the network as a 3D grid of cells that pass signals to their 5x5x5 neighbourhood every moment.
Same job as the CTM (hear sound frames continuously, then answer letter by letter while hearing its own last letter), but laid out so that
one moment of the whole brain is ONE 3D convolution - massively parallel on any GPU.

  cell state:  C numbers per cell (a cell carries several signals at once)
  bonds:       a 5x5x5 neighbourhood rule shared by all cells (C x C x 5x5x5), times a per-cell gain and bias (each cell tunes its own bonds)
  plasticity:  fast bond changes in use - each cell has a trace that grows when it and its neighbourhood fire together and fades otherwise
  input:       sound frame + the letter it just wrote, injected on one face of the cube (the 'ear')
  output:      letters read from the opposite face (the 'mouth')
  leak:        every cell slowly relaxes to rest (signals are damped)"""
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

BOS, NONE, EOS = 256, 257, 0


class CACore(nn.Module):
    def __init__(self, G=12, C=8, n_mel=40, emb=16, plastic=True, hex=False, k=5, sep=False):
        super().__init__()
        self.G, self.C = G, C
        # hex=True: each layer is a hexagonal grid (axial coordinates q, r); a cell's bonds reach the 19 cells within 2 hex steps in its own layer and
        # in the 2 layers above and below (stacked hex sheets, like a honeycomb tower) - done as the 5x5x5 kernel times a fixed hexagon mask
        m = torch.ones(k, k, k)
        if hex and k == 5:
            for dq in range(-2, 3):
                for dr in range(-2, 3):
                    if abs(dq + dr) > 2: m[:, dq + 2, dr + 2] = 0
        self.register_buffer("bond_mask", m[None, None])
        self.hex = hex
        self.bond = nn.Conv3d(C, C, k, padding=k // 2, bias=False)          # the shared k x k x k neighbourhood rule (5 = original; 3 = 4.6x cheaper)
        self.k, self.sep = k, sep
        if sep:                                                            # separable bonds: each signal spreads to its neighbourhood on its own (k^3 per signal),
            self.bond = nn.Conv3d(C, C, k, padding=k // 2, groups=C, bias=False)   # then the signals mix inside the cell (C x C): ~10x less arithmetic
            self.mix = nn.Conv3d(C, C, 1, bias=False)
            with torch.no_grad(): self.bond.weight.mul_(0.5); self.mix.weight.mul_(0.6)
        with torch.no_grad(): self.bond.weight.mul_(0.6 * (8 / C) ** 0.5)          # keep the total drive per cell the same for any number of channels (C=16 at 0.6 blew up)
        self.gain = nn.Parameter(torch.ones(1, C, G, G, G))                # each cell's own bond strength
        self.bias = nn.Parameter(torch.zeros(1, C, G, G, G))
        self.raw_tau = nn.Parameter(torch.zeros(1, C, 1, 1, 1))            # per-channel leak speed
        self.emb = nn.Embedding(258, emb)
        self.ear = nn.Linear(n_mel + emb, C * G * G)                       # input face (z = 0)
        self.mouth = nn.Linear(C * G * G, 256)                             # output face (z = G-1)
        self.can_plastic = plastic
        self.eta = nn.Parameter(torch.tensor(0.0))                         # fast-plasticity rate (learned; starts off)
        self.register_buffer("silence", torch.zeros(n_mel))
        self.plastic, self.ckpt, self.want_pred, self.track_corr, self.pred_k = False, False, False, False, 1
        self.E = G ** 3 * 125 * C * C

    def neigh(self, r):
        """signals arriving from the neighbourhood (the bonds)"""
        if self.sep: return self.mix(F.conv3d(r, self.bond.weight * self.bond_mask, padding=self.k // 2, groups=self.C))
        return F.conv3d(r, self.bond.weight * self.bond_mask, padding=self.k // 2)

    def tau(self): return 1.5 + F.softplus(self.raw_tau) * 4

    def step(self, x, h, mel_t, fb):
        inp = self.ear(torch.cat([mel_t, self.emb(fb)], -1)).view(-1, self.C, self.G, self.G)
        r = torch.tanh(x)
        rec = self.neigh(r) * (self.gain + h)                                # signals from the 5x5x5 neighbourhood
        drive = rec + self.bias
        drive = torch.cat([drive[:, :, :1] + inp[:, :, None], drive[:, :, 1:]], 2)   # the ear sits on face z=0
        x = x + (-x + drive) / self.tau()                                  # leaky: signals are slightly damped
        if self.plastic:                                                    # bonds that fire together get stronger for a while
            h = 0.95 * h + self.eta * (torch.tanh(x) * torch.tanh(rec)).detach()
            h = h.clamp(-0.5, 0.5)
        return x, h

    def _run(self, x, h, mels, fbs):
        outs = []
        for t in range(mels.shape[1]):
            x, h = self.step(x, h, mels[:, t], fbs[:, t])
            outs.append(torch.tanh(x[:, :, -1]).flatten(1))                  # the mouth face
        return x, h, torch.stack(outs, 1)

    def forward(self, mel, targets, S=4, blind=None, chunk=48, **kw):
        B, Ta, _ = mel.shape; L = targets.shape[1]; T = Ta + L * S
        full = torch.cat([mel, self.silence.expand(B, T - Ta, -1)], 1)
        prev = torch.cat([torch.full((B, 1), BOS, device=mel.device), targets[:, :-1]], 1)
        prev = torch.where(prev < 0, torch.full_like(prev, NONE), prev)
        if blind is not None: prev = torch.where(blind[:, None], torch.full_like(prev, NONE), prev)
        fb = torch.cat([torch.full((B, Ta), NONE, device=mel.device), prev.repeat_interleave(S, 1)], 1)
        x = mel.new_zeros(B, self.C, self.G, self.G, self.G); h = torch.zeros_like(x)
        outs = []
        for s in range(0, T, chunk):
            if self.ckpt and self.training: x, h, o = checkpoint(self._run, x, h, full[:, s:s + chunk], fb[:, s:s + chunk], use_reentrant=False)
            else: x, h, o = self._run(x, h, full[:, s:s + chunk], fb[:, s:s + chunk])
            outs.append(o)
        outs = torch.cat(outs, 1)
        emit = Ta + torch.arange(L, device=mel.device) * S + S - 1
        return self.mouth(outs[:, emit])

    @torch.no_grad()
    def generate(self, mel, max_len=40, S=4, **kw):
        x = mel.new_zeros(1, self.C, self.G, self.G, self.G); h = torch.zeros_like(x)
        none = torch.full((1,), NONE, device=mel.device)
        for t in range(mel.shape[1]): x, h = self.step(x, h, mel[:, t], none)
        out, last = [], torch.full((1,), BOS, device=mel.device)
        for _ in range(max_len):
            for _ in range(S): x, h = self.step(x, h, self.silence[None], last)
            c = self.mouth(torch.tanh(x[:, :, -1]).flatten(1)).argmax(1)
            if c.item() == EOS: break
            out.append(c.item()); last = c
        return bytes(out).decode("latin1")

    # the CTM's structural-change hooks do not apply to a fixed grid
    def move_neurons(self): return None
    def sleep(self, rho=None): return {}


class CAInner(CACore):
    """The cellular automaton with the same tools that made the main model work:
       hearing   - a listening head reads letter evidence from the grid while sound comes in (trained with CTC, a training aid)
       inner speech - after hearing, the recognised words are read back to itself, letter by letter, through the ear face
       thinking  - silent moments before answering
       alignment - each sample answers right after its own read-back (training == talking)
    Drop-in for train_comp.py (--core ca)."""
    def __init__(self, G=12, C=8, n_mel=40, emb=16, hex=False, think=32):
        super().__init__(G=G, C=C, n_mel=n_mel, emb=emb, plastic=False, hex=hex)
        self.hear_head = nn.Linear(C * G * G, 257)                         # reads the 'temporal lobe' face (x = 0)
        self.want_ctc, self.ctc, self.ctc_tail, self.inner_max, self.inner_S = False, None, 40, 90, 2
        self.use_mem = self.use_copy = self.echo = False
        self.use_inner, self.think, self.reply_S = True, think, 4
        self.vocab, self.vocab_list, self.skill_state = None, [], None
        self.num_head = nn.Linear(1, 1)                                     # unused (keeps the trainer's optional skill loss happy)
        self.n_out = C * G * G

    def ctc_head(self, feats): return self.hear_head(feats)
    def prewire_copy(self): pass
    def _hear_feats(self, x): return torch.tanh(x[:, :, :, 0]).flatten(1)

    def _run2(self, x, h, mels, fbs):
        outs, hears = [], []
        for t in range(mels.shape[1]):
            x, h = self.step(x, h, mels[:, t], fbs[:, t])
            outs.append(torch.tanh(x[:, :, -1]).flatten(1)); hears.append(self._hear_feats(x))
        return x, h, torch.stack(outs, 1), torch.stack(hears, 1)

    def _sweep(self, full, fb, chunk=48):
        B = full.shape[0]; x = full.new_zeros(B, self.C, self.G, self.G, self.G); h = torch.zeros_like(x); O, Hs = [], []
        for s in range(0, full.shape[1], chunk):
            if self.ckpt and self.training: x, h, o, hh = checkpoint(self._run2, x, h, full[:, s:s + chunk], fb[:, s:s + chunk], use_reentrant=False)
            else: x, h, o, hh = self._run2(x, h, full[:, s:s + chunk], fb[:, s:s + chunk])
            O.append(o); Hs.append(hh)
        return torch.cat(O, 1), torch.cat(Hs, 1)

    def encode(self, mel, chunk=48):
        fb = torch.full(mel.shape[:2], NONE, device=mel.device, dtype=torch.long)
        _, hs = self._sweep(mel, fb, chunk)
        self.ctc = self.hear_head(hs) if self.want_ctc else None
        return None, None

    def forward(self, mel, targets, S=4, chunk=48, blind=None, inner=None, tail=None, prev_noise=0.0, prev_tokens=None, **kw):
        B, Ta, _ = mel.shape; L = targets.shape[1]
        Li = inner.shape[1] if inner is not None else 0; Si = self.inner_S
        if tail is None: tail = self.ctc_tail if inner is not None else 0
        th = self.think if inner is not None else 0
        T = Ta + tail + Li * Si + th + L * S
        full = torch.cat([mel, self.silence.expand(B, T - Ta, -1)], 1)
        prev = torch.cat([torch.full((B, 1), BOS, device=mel.device), targets[:, :-1]], 1) if prev_tokens is None else prev_tokens
        prev = torch.where(prev < 0, torch.full_like(prev, NONE), prev)
        if prev_noise > 0 and self.training:
            slip = (torch.rand(prev.shape, device=prev.device) < prev_noise) & (prev < 256)
            prev = torch.where(slip, torch.randint(97, 123, prev.shape, device=prev.device), prev)
        if blind is not None: prev = torch.where(blind[:, None], torch.full_like(prev, NONE), prev)
        li = (inner >= 0).sum(1) if inner is not None else torch.zeros(B, dtype=torch.long, device=mel.device)
        start = Ta + tail + li * Si + th
        fb = torch.full((B, T), NONE, device=mel.device, dtype=torch.long)
        if inner is not None: fb[:, Ta + tail: Ta + tail + Li * Si] = torch.where(inner < 0, torch.full_like(inner, NONE), inner).repeat_interleave(Si, 1)
        fb.scatter_(1, start[:, None] + torch.arange(L * S, device=mel.device)[None], prev.repeat_interleave(S, 1))
        outs, hears = self._sweep(full, fb, chunk)
        if self.want_ctc: self.ctc = self.hear_head(hears[:, :Ta + self.ctc_tail])
        emit = start[:, None] + torch.arange(L, device=mel.device)[None] * S + S - 1
        return self.mouth(outs.gather(1, emit[..., None].expand(-1, -1, outs.shape[-1])))

    def greedy_text(self, logp):
        best = logp.argmax(-1).tolist(); s, prev = [], 256
        for c in best:
            if c != prev and c != 256: s.append(c)
            prev = c
        return s[: self.inner_max]

    @torch.no_grad()
    def transcribe(self, mel):
        x = mel.new_zeros(1, self.C, self.G, self.G, self.G); h = torch.zeros_like(x); none = torch.full((1,), NONE, device=mel.device); hs = []
        for t in range(mel.shape[1] + self.ctc_tail):
            x, h = self.step(x, h, mel[:, t] if t < mel.shape[1] else self.silence[None], none); hs.append(self._hear_feats(x))
        return bytes(self.greedy_text(self.hear_head(torch.stack(hs, 1))[0]))

    @torch.no_grad()
    def generate(self, mel, max_len=40, S=None, text=None, force=None, **kw):
        S = S or self.reply_S
        x = mel.new_zeros(1, self.C, self.G, self.G, self.G); h = torch.zeros_like(x); none = torch.full((1,), NONE, device=mel.device); hs = []
        for t in range(mel.shape[1] + self.ctc_tail):
            x, h = self.step(x, h, mel[:, t] if t < mel.shape[1] else self.silence[None], none); hs.append(self._hear_feats(x))
        txt = list(text) if text is not None else self.greedy_text(self.hear_head(torch.stack(hs, 1))[0])
        self.last_heard = bytes(txt).decode("latin1")
        for c in txt:
            for _ in range(self.inner_S): x, h = self.step(x, h, self.silence[None], torch.full((1,), c, device=mel.device))
        for _ in range(self.think): x, h = self.step(x, h, self.silence[None], none)
        out, last = [], torch.full((1,), BOS, device=mel.device)
        for ci in range(max_len):
            for _ in range(S): x, h = self.step(x, h, self.silence[None], last)
            c = self.mouth(torch.tanh(x[:, :, -1]).flatten(1)).argmax(1)
            if force is not None:
                out.append(int(c));
                if ci + 1 >= len(force): break
                last = torch.full((1,), int(force[ci]), device=mel.device); continue
            if c.item() == EOS: break
            out.append(c.item()); last = c
        return bytes(out).decode("latin1", "replace")
