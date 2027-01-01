"""PIPES AND VALVES: a grid brain that can be trained in parallel over time.

The user's idea: treat the grid as pipes with valves instead of many separate nodes.  Each cell holds C signals (flows).  Per layer, a cell's flow
only leaks and gets topped up:          h_t = a_t * h_(t-1) + (1 - a_t) * in_t
where the VALVE a_t (0..1, per cell and signal) and the inflow in_t are set by what arrives through the PIPES from the 3x3x3 (or 5x5x5) neighbourhood
in the layer below at that moment.  Because a cell's own flow is never squashed inside the loop, the whole time line can be computed at once (a
parallel scan), not moment by moment - that is the speed-up.  Signals cross the grid by going up through stacked pipe layers (each layer moves
them one neighbourhood further); squashing happens between layers.  Valves near 1 hold a signal for a long time (memory), near 0 pass it straight on.

Live it runs moment by moment exactly like the other cores (same equations, recurrent form)."""
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import pipes_fast

NONE = 257


def scan_log(a, b, h0):
    """Same result as scan(), in O(T) work: h_t = sum_k (prod_{j=k+1..t} a_j) b_k + (prod_{j<=t} a_j) h0, done in log space so it stays exact for
    long holds and fast leaks alike.  Signs of b are handled by splitting it into positive and negative parts."""
    la = torch.log(a.clamp(min=1e-6))
    L = torch.cumsum(la, 1)                                                   # log of the product of valves up to t
    tiny = -1e4
    lp = torch.where(b > 0, torch.log(b.clamp(min=1e-30)), torch.full_like(b, tiny))
    ln = torch.where(b < 0, torch.log((-b).clamp(min=1e-30)), torch.full_like(b, tiny))
    hp = torch.exp(L + torch.logcumsumexp(lp - L, 1)); hn = torch.exp(L + torch.logcumsumexp(ln - L, 1))
    return hp - hn + torch.exp(L) * h0.unsqueeze(1)


def scan_cumprod(a, b, h0, block=16):
    """Same recurrence, cheapest form: inside blocks of 16 moments use running products (no log/exp), carry the flow between blocks.
    a is clamped >= 0.05, so a product of 16 valves is >= 1.5e-21 and the division stays exact in float32."""
    B, T = a.shape[:2]; outs = []; h = h0
    for s in range(0, T, block):
        A = a[:, s:s + block].clamp(min=0.05); Bb = b[:, s:s + block]
        P = torch.cumprod(A, 1)
        hb = P * (h.unsqueeze(1) + torch.cumsum(Bb / P, 1))
        outs.append(hb); h = hb[:, -1]
    return torch.cat(outs, 1)


SCAN = {'fn': None}


class LinScan(torch.autograd.Function):
    """h_t = a_t*h_(t-1) + b_t with a hand-written backward: the gradient of a linear recurrence is the same recurrence run backwards in time
    (g_t = dL/dh_t + a_(t+1) g_(t+1)), so both directions are one fast scan each and autograd stores nothing inside."""
    @staticmethod
    def forward(ctx, a, b, h0):
        with torch.no_grad(): h = SCAN['fn'](a, b, h0)
        ctx.save_for_backward(a, h, h0); return h

    @staticmethod
    def backward(ctx, dh):
        a, h, h0 = ctx.saved_tensors
        with torch.no_grad():
            a_next = torch.cat([a[:, 1:], torch.ones_like(a[:, :1])], 1)             # a_(t+1); nothing after the last moment
            g = SCAN['fn'](a_next.flip(1), dh.flip(1), torch.zeros_like(h0)).flip(1)   # reverse-time scan
            h_prev = torch.cat([h0.unsqueeze(1), h[:, :-1]], 1)
            da = g * h_prev; db = g; dh0 = a[:, 0] * g[:, 0]
        return da, db, dh0


def scan(a, b, h0):
    """h_t = a_t*h_(t-1) + b_t for all t at once (recursive doubling over the time axis 1).  a,b: (B,T,...), h0: (B,...)."""
    A, Bv, d, T = a, b, 1, a.shape[1]
    while d < T:
        Bv = torch.cat([Bv[:, :d], Bv[:, d:] + A[:, d:] * Bv[:, :-d]], 1)
        A = torch.cat([A[:, :d], A[:, d:] * A[:, :-d]], 1)
        d *= 2
    return Bv + A * h0.unsqueeze(1)


def _taps(xp, offs, p, shape, w, sign=1):
    """sum_i w[:, i] * (padded xp shifted by sign*offs[i])"""
    G0, G1, G2 = shape; out = None
    for i, (a, b, c) in enumerate(offs):
        s = xp[:, :, p + sign * a:p + sign * a + G0, p + sign * b:p + sign * b + G1, p + sign * c:p + sign * c + G2]
        t = w[:, i].view(1, -1, 1, 1, 1) * s
        out = t if out is None else out.add_(t)
    return out


class DWTaps(torch.autograd.Function):
    """depthwise 'pipes': out[z] = sum_i w_i * x[z + off_i] (zero outside).  Hand-written backward: no per-slice zero tensors."""
    @staticmethod
    def forward(ctx, x, w, offs, p):
        xp = F.pad(x, (p,) * 6); ctx.save_for_backward(x, w); ctx.offs, ctx.p = offs, p
        return _taps(xp, offs, p, x.shape[2:], w)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors; offs, p = ctx.offs, ctx.p; G0, G1, G2 = x.shape[2:]
        gp = F.pad(g, (p,) * 6); gx = _taps(gp, offs, p, x.shape[2:], w, sign=-1)
        xp = F.pad(x, (p,) * 6)
        gw = torch.stack([(g * xp[:, :, p + a:p + a + G0, p + b:p + b + G1, p + c:p + c + G2]).sum((0, 2, 3, 4)) for a, b, c in offs], 1)
        return gx, gw, None, None


class DWPipes(nn.Module):
    """depthwise k^3 pipes as shifted multiply-adds (no grouped Conv3d, whose GPU backward is slow).
    mode 'shift': exactly the depthwise conv (k^3 taps).  mode 'axes': flow along z, then y, then x (3k taps, a cheaper pipe shape)."""
    def __init__(self, C, k, mode='shift'):
        super().__init__()
        self.k, self.mode, p = k, mode, k // 2
        r = range(-p, p + 1)
        if mode == 'shift':
            self.weight = nn.Parameter(nn.Conv3d(C, C, k, groups=C).weight.detach().clone())
            self.offs = [(a, b, c) for a in r for b in r for c in r]
        else:
            self.weight = nn.Parameter(torch.randn(3, C, k) / k + torch.eye(k)[p].view(1, 1, k) * 0.5)
            self.axes = [[tuple(o if d == ax else 0 for d in range(3)) for o in r] for ax in range(3)]
        self.bias = nn.Parameter(torch.zeros(C))

    def forward(self, x):                                                        # x: (N, C, G, G, G)
        p = self.k // 2
        if self.mode == 'shift': out = DWTaps.apply(x, self.weight.flatten(1), self.offs, p)
        else:
            out = x
            for ax in range(3): out = DWTaps.apply(out, self.weight[ax], self.axes[ax], p)
        return out + self.bias.view(1, -1, 1, 1, 1)


class DW2D(nn.Module):
    """depthwise k^3 conv computed as ONE depthwise 2D conv (depth folded into the batch, k output channels per signal = one per z-tap) plus k shifted adds
    along depth.  Same maths as nn.Conv3d(C, C, k, groups=C) (weights have its layout), but uses cuDNN's 2D depthwise path instead of PyTorch's slow native 3D kernel."""
    def __init__(self, C, k):
        super().__init__()
        ref = nn.Conv3d(C, C, k, groups=C); self.weight = nn.Parameter(ref.weight.detach().clone()); self.bias = nn.Parameter(ref.bias.detach().clone()); self.C, self.k = C, k

    def forward(self, x):                                                        # (N, C, Gz, Gy, Gx)
        N, C, Gz, Gy, Gx = x.shape; k, p = self.k, self.k // 2
        x2 = x.permute(0, 2, 1, 3, 4).reshape(N * Gz, C, Gy, Gx)
        u = F.conv2d(x2, self.weight.reshape(C * k, 1, k, k), None, padding=p, groups=C)          # (N*Gz, C*k, Gy, Gx)
        u = u.view(N, Gz, C, k, Gy, Gx); out = None
        for i in range(k):
            s = i - p; ui = u[:, :, :, i]                                        # out[z] += u_i[z + s]
            if s > 0: ui = F.pad(ui[:, s:], (0, 0, 0, 0, 0, 0, 0, s))
            elif s < 0: ui = F.pad(ui[:, :Gz + s], (0, 0, 0, 0, 0, 0, -s, 0))
            out = ui if out is None else out + ui
        return out.permute(0, 2, 1, 3, 4) + self.bias.view(1, -1, 1, 1, 1)


NOISE = {'on': False, 'mm': 0.0, 'droop': 0.0, 'state': 0.0}   # --pipe_noise mm,droop,state: ANALOG-HARDWARE training noise (fresh weight mismatch every pass, valve leak, noise on the stored state); training only, off at eval
AXIS = {'on': False}      # --axis_only: pipes touch only the 6 face neighbours (x, y, z +-1) and the cell itself, not the 27-cell block (hardware: one link per axis)


class PipeLayer(nn.Module):
    def __init__(self, G, C, k, sep=False, dw='conv', spatial=True, place=False):
        super().__init__()
        if not spatial:                                                          # a 'floor' with no neighbour flow: signals only mix inside each cell (much cheaper)
            self.pipes = nn.Conv3d(C, 2 * C, 1); pw = self.pipes
        elif sep:                                                                  # cheap pipes: each signal flows to neighbours on its own, then signals mix in the cell
            first = nn.Conv3d(C, C, k, padding=k // 2, groups=C) if dw == 'conv' else DW2D(C, k) if dw == 'z2d' else DWPipes(C, k, dw)
            self.pipes = nn.Sequential(first, nn.Conv3d(C, 2 * C, 1))
            pw = self.pipes[1]
            if AXIS['on'] and dw == 'conv' and k == 3:
                msk = torch.zeros(1, 1, 3, 3, 3); msk[0, 0, 1, 1, 1] = 1
                for d in (-1, 1): msk[0, 0, 1 + d, 1, 1] = msk[0, 0, 1, 1 + d, 1] = msk[0, 0, 1, 1, 1 + d] = 1
                with torch.no_grad(): first.weight.mul_(msk)
                first.weight.register_hook(lambda g, m=msk: g * m.to(device=g.device, dtype=g.dtype))
        else:
            self.pipes = nn.Conv3d(C, 2 * C, k, padding=k // 2)                 # what flows in from the neighbourhood, and how far each valve opens
            pw = self.pipes
        self.cell = nn.Parameter(torch.zeros(1, C, G, G, G))                     # each cell's own tuning
        self.cell_valve = nn.Parameter(torch.zeros(1, C, G, G, G)) if place else None     # PER-PLACE valve: every cell can hold its signals longer or shorter than its neighbours (the same wiring everywhere was a brain gap)
        self.cell_gain = nn.Parameter(torch.zeros(1, C, G, G, G)) if place else None      # PER-PLACE gain of what flows in (exp of this; zero = as before)
        with torch.no_grad():
            pw.weight.mul_(0.5)
            pw.bias[C:].copy_(torch.linspace(0.0, 4.0, C))               # valves from 'pass straight on' (0.5) to 'hold for ~50 moments' (0.98)
        self.C = C

    def _noisy_pipes(self, x):                                                   # same maths as self.pipes(x) with random weight mismatch (separable pipes only)
        if isinstance(self.pipes, nn.Sequential) and isinstance(self.pipes[0], nn.Conv3d) and isinstance(self.pipes[1], nn.Conv3d):
            c1, c2, mm = self.pipes[0], self.pipes[1], NOISE['mm']
            w1 = c1.weight * (1 + mm * torch.randn_like(c1.weight)); w2 = c2.weight * (1 + mm * torch.randn_like(c2.weight))
            return F.conv3d(F.conv3d(x, w1, c1.bias, padding=c1.padding, groups=c1.groups), w2, c2.bias)
        return self.pipes(x)

    def gates(self, x):                                                          # x: (N, C, G, G, G) -> valve a, inflow b
        noisy = NOISE['on'] and self.training
        z = self._noisy_pipes(x) if noisy else self.pipes(x); inflow, valve = z[:, :self.C] + self.cell, z[:, self.C:]
        if self.cell_gain is not None: inflow = inflow * torch.exp(self.cell_gain)
        if self.cell_valve is not None: valve = valve + self.cell_valve
        valve = torch.sigmoid(valve)
        if noisy:
            b = (1 - valve) * inflow
            if NOISE['state']: b = b + NOISE['state'] * torch.randn_like(b)
            if NOISE['droop']: valve = valve * (1 - NOISE['droop'])
            return valve, b
        return valve, (1 - valve) * inflow


class LiveStep(nn.Module):
    """One moment of the whole brain as a single module (state stacked as (L,B,C,G,G,G)) so it can be traced, frozen and fused for fast live running."""
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, hs, mel, fb):
        m = self.m; x = m._input(mel, fb); new = []
        for li, lay in enumerate(m.layers):
            a, b = lay.gates(x); h = a * hs[li] + b; new.append(h); x = x + torch.tanh(h)
        top = x.mean(2) if m.mouth_kind == 'mean' else x[:, :, m.G // 2:].mean(2) if m.mouth_kind == 'upper' else x[:, :, -1]
        return torch.stack(new), m.mouth(torch.tanh(top).flatten(1))


class StreamPipe(nn.Module):
    def __init__(self, G=8, C=16, L=8, k=3, n_mel=40, emb=16, spont=0.0, chunk=128, sep=False, fast_scan=True, scan_kind='log', mouth='face', dw='conv', rates=None, spatial_every=1, n_aux=0, n_kind=0, motor=0, inner=0, listen=0, area=0, predict=0, recall=0, episode=0, recency=0, area_h=384, area_l=2, hear_at=None, eye_dim=0, n_ops=0, n_opsg=0, talk=0, talk_att=0, talk_vq=0, topdown=0, place=0):
        super().__init__()
        self.mouth_kind = mouth
        self.rates = list(rates) if rates else [1] * L                           # clockwork: layer li updates every rates[li] moments (slow floors on top)
        assert len(self.rates) == L and all(chunk % r == 0 for r in self.rates), 'chunk must be a multiple of every layer rate'
        if mouth == 'face' and (L // spatial_every) * (k // 2) < G - 1:                             # flow moves one neighbourhood per layer, so the far face must be reachable
            raise ValueError(f'pipes: ear at z=0 cannot reach the mouth at z={G-1} through {L} layers of size-{k} pipes (reach {L*(k//2)}); use mouth="mean" or more layers')
        self.G, self.C, self.L, self.spont, self.chunk, self.ckpt = G, C, L, spont, chunk, False
        self.hear_at = L // 2 if hear_at is None else hear_at                  # the hearing aid reads the grid after this layer
        self.emb = nn.Embedding(258, emb)
        self.ear = nn.Linear(n_mel + emb, C * G * G)                             # sound + its own last letter -> the face z=0
        self.layers = nn.ModuleList([PipeLayer(G, C, k, sep, dw, spatial=(i % spatial_every == 0), place=bool(place)) for i in range(L)])
        self.fast_scan = fast_scan
        SCAN['fn'] = scan_cumprod if scan_kind == 'cumprod' else scan_log
        self.mouth = nn.Linear(C * G * G, 257)                                   # top layer, face z=G-1
        self.hear_head = nn.Linear(C * G * G, 257)                               # layer L//2, face x=0 (training aid)
        self.td_in = self.td_out = None
        if topdown:                                                                  # TOP-DOWN FEEDBACK: what the top layer held one chunk ago flows back down onto the ear face (zero at first: a warm-started brain behaves exactly as before)
            self.td_in = nn.Linear(C * G * G, topdown); self.td_out = nn.Linear(topdown, C * G * G); nn.init.zeros_(self.td_out.weight); nn.init.zeros_(self.td_out.bias)
        self.hear_area = None
        if area:                                                                     # HEARING AREA: a recurrent helper for the hearing head (hear_area.py)
            import hear_area; self.hear_area = hear_area.HearArea(C * G * G, n_mel, h=area_h, layers=area_l, predict=bool(predict))
        self.eye = nn.Linear(eye_dim, C * G * G) if eye_dim else None            # the EYES: a small picture (flattened) lands on the y=0 face of the grid, like the ear's sound lands on z=0
        self.kind = nn.Linear(C * G * G, n_kind) if n_kind else None             # training aid: what KIND of question is it (greeting, name, sum, ...)?
        self.aux = nn.Linear(C * G * G, n_aux) if n_aux else None                # training aid: which ANSWER is this question?  (read just before it starts to answer)
        self.ops = nn.Linear(C * G * G, n_ops) if n_ops else None                # training aid: WHICH TWO NUMBERS does the question contain (first and second operand, 21-way each), read just before it answers
        self.motor_n = motor                                                     # SPEECH AREA: a small recurrent network between understanding and the mouth
        if motor:                                                                # (it keeps its place in the word it is saying; learned like everything else)
            self.motor_in = nn.Linear(C * G * G, 128); self.motor_fb = nn.Embedding(258, 32)
            self.motor = nn.GRU(160, motor, batch_first=True); self.motor_out = nn.Linear(motor, 257)
            nn.init.zeros_(self.motor_out.weight); nn.init.zeros_(self.motor_out.bias)    # silent at first: a warm-started brain behaves exactly as before
        self.inner = nn.Linear(257, 128, bias=False) if (inner and motor) else None   # INNER EAR: the speech area also hears the model's OWN guess of the letters it is listening to (the hearing head)
        if self.inner is not None: nn.init.zeros_(self.inner.weight)                     # (zero at first: a warm-started brain behaves exactly as before)
        self.listen = None
        if listen and motor:                                                         # LISTENING MEMORY: the speech area can look back at what it heard (listen_mem.py)
            import listen_mem; self.listen = listen_mem.ListenMem(C * G * G, motor, n_mel, look2=(listen >= 2), recall=int(recall), episode=int(episode), recency=int(recency))
        self.ops_g = nn.Linear(motor, n_opsg) if (n_opsg and motor) else None    # training aid: the SPEECH AREA's own state must hold both numbers of the question (read in the same quiet moments)
        self.talk_n = talk                                                       # TALKING: a small recurrent speech head turns the speech area's state into the sound of the reply, frame by frame, hearing its own last frame (like it hears its own letters)
        if talk and motor:
            self.t_in = nn.Linear(motor + C * G * G, 256); self.t_prev = nn.Linear(n_mel, 64)
            self.t_gru = nn.GRU(256 + 64, talk, batch_first=True); self.t_out = nn.Linear(talk, n_mel)
            nn.init.zeros_(self.t_out.weight); nn.init.zeros_(self.t_out.bias)
            self.talk_vq = talk_vq                                               # CODEBOOK OUTPUT: the head picks one of K learned sound shapes per frame (a choice, not an average), so the sound cannot blur
            if talk_vq:
                self.t_out = nn.Linear(talk, talk_vq); self.register_buffer("t_code", torch.zeros(talk_vq, n_mel)); self.register_buffer("t_code_ready", torch.zeros(1))
            self.talk_att = talk_att                                             # ATTENTION: the head looks back over the letters it is writing (the speech outlasts the letters ~4x, so a frame-by-frame view of the speech area forgets what comes next)
            if talk_att:
                self.t_k = nn.Linear(256 + 8, 128); self.t_q = nn.Linear(talk, 128); self.t_v = nn.Linear(256, 256)
                self.t_gru2 = nn.GRU(256 + 64 + 256, talk, batch_first=True)
        self._gm = self._tf = None; self._amask = None; self.talk_att = getattr(self, 'talk_att', 0); self.talk_vq = getattr(self, 'talk_vq', 0)
        self.register_buffer("silence", torch.zeros(n_mel))

    def _input(self, mel, fb, td=None):                                          # (..., 40), (...) -> (..., C, G, G, G) with the ear face filled; td: the top layer's features one chunk ago (..., C*G*G)
        img = None
        if mel.shape[-1] > 40: img, mel = mel[..., 40:], mel[..., :40]            # frames carry [40 sound bands | the picture]; a model without eyes just hears the sound
        u = self.ear(torch.cat([mel, self.emb(fb)], -1)).view(*mel.shape[:-1], self.C, self.G, self.G)
        if td is not None and self.td_in is not None: u = u + self.td_out(torch.tanh(self.td_in(td))).view(u.shape).to(u.dtype)
        x = u.new_zeros(*u.shape[:-2], self.G, self.G, self.G)
        x[..., 0, :, :] = u
        if img is not None and self.eye is not None: x[..., 0, :] = x[..., 0, :] + self.eye(img).view(*mel.shape[:-1], self.C, self.G, self.G)
        if self.spont > 0: x = x + self.spont * (torch.rand_like(x) < 0.01).float() * torch.randn_like(x)
        return x

    # ---- training: whole time line in parallel (chunk by chunk, carrying each layer's flow over) ----
    def _chunk(self, mel_c, fb_c, *hs, td=None):
        B, Tc = mel_c.shape[:2]; x = self._input(mel_c, fb_c, td); new, hear = [], None
        for li, lay in enumerate(self.layers):
            r = self.rates[li]; scn = LinScan.apply if self.fast_scan else scan
            if r == 1:
                a, b = lay.gates(x.reshape(B * Tc, self.C, self.G, self.G, self.G))
                h = scn(a.view(B, Tc, *a.shape[1:]), b.view(B, Tc, *b.shape[1:]), hs[li])
                new.append(h[:, -1]); x = x + torch.tanh(h)
            else:                                                                # slow floor: fires at the END of each window of r moments (mean of the window), its answer is used from the NEXT window on
                pad = (-Tc) % r; xp = x if pad == 0 else torch.cat([x, x[:, -1:].expand(-1, pad, -1, -1, -1, -1)], 1); Tn = xp.shape[1] // r
                pooled = xp.reshape(B, Tn, r, self.C, self.G, self.G, self.G).mean(2)
                a, b = lay.gates(pooled.reshape(B * Tn, self.C, self.G, self.G, self.G))
                h = scn(a.view(B, Tn, *a.shape[1:]), b.view(B, Tn, *b.shape[1:]), hs[li])          # (B, Tn, ...)
                new.append(h[:, -1])
                held = torch.cat([hs[li].unsqueeze(1), h[:, :-1]], 1).repeat_interleave(r, dim=1)[:, :Tc]
                x = x + torch.tanh(held)
            if li == self.hear_at: hear = torch.tanh(x[:, :, :, :, 0]).flatten(2)
        top = x.mean(3) if self.mouth_kind == 'mean' else x[:, :, :, self.G // 2:].mean(3) if self.mouth_kind == 'upper' else x[:, :, :, -1]         # mean: the mouth listens to the whole top layer (every depth)
        return (torch.tanh(top).flatten(2), hear, *new)

    def forward(self, mel, fb):
        B, T, _ = mel.shape
        if getattr(self, "fast_core", False) and not (NOISE['on'] and self.training) and self.td_in is None and self.layers[0].cell_valve is None and pipes_fast.supported(self):      # persistent GPU kernels (pipes_fast.py): same equations, ~no memory traffic
            feats, heard = pipes_fast.run_core(self, mel, fb, amin=getattr(self, "fast_amin", 0.05))
        else:
            hs = [mel.new_zeros(B, self.C, self.G, self.G, self.G) for _ in range(self.L)]; O, Hs = [], []; prev = None
            for s in range(0, T, self.chunk):
                args = (mel[:, s:s + self.chunk], fb[:, s:s + self.chunk], *hs); kw = {}
                if self.td_in is not None:                                           # moment t hears the top layer's features of moment t - chunk (nothing yet in the first chunk)
                    Tc = args[0].shape[1]; kw['td'] = mel.new_zeros(B, Tc, self.C * self.G * self.G) if prev is None else prev[:, :Tc]
                out = checkpoint(self._chunk, *args, use_reentrant=False, **kw) if (self.ckpt and self.training) else self._chunk(*args, **kw)
                O.append(out[0]); Hs.append(out[1]); hs = list(out[2:]); prev = out[0]
            feats = torch.cat(O, 1); heard = torch.cat(Hs, 1)
        said = self.mouth(feats); hl = self.hear_head(heard)
        if self.hear_area is not None: hl = hl + self.hear_area(heard, mel[..., :40], self.silence).to(hl.dtype)
        if self.motor_n:
            add = self._speech(feats, fb, None, hl)[0]
            if self.listen is not None: add = add + self.listen(mel[..., :40], self.silence, fb, heard, hl.detach().float().softmax(-1)[..., :256], self._g).to(add.dtype)
            said = said + add
        outs = (said, hl)
        if self.training and self.ops is not None: self._ops = self.ops(feats)       # read by the training loop (not part of the outputs: every other path stays as it was)
        if self.training:
            if self.aux is not None: outs = outs + (self.aux(feats),)
            if self.kind is not None: outs = outs + (self.kind(feats),)
        return outs

    def _speech(self, feats, fb, mh, hl=None):                                   # (B, T, features), (B, T) own letters, memory, hearing-head letters -> (what to add to the mouth, memory)
        u = self.motor_in(feats)
        if self.inner is not None and hl is not None:
            p = hl.detach().float().softmax(-1); p = torch.cat([p[..., :256], torch.zeros_like(p[..., 256:])], -1)   # letters only: the ever-present 'blank' would act as a huge extra bias
            u = u + 10.0 * self.inner(p).to(u.dtype)                  # gain: starting from zero the link otherwise stays too weak to matter (rms .011 after 90 min)
        inp = torch.cat([torch.tanh(u), self.motor_fb(fb)], -1)
        with torch.autocast(device_type=feats.device.type, enabled=False):
            if mh is None and getattr(self, "gru_fast", False) and self.training and torch.is_grad_enabled() and inp.dim() == 3:
                import gru_fast
                if gru_fast.supported(inp, self.motor_n): g, mh = gru_fast.run(inp.float(), self.motor), None          # one tensor-core kernel per time step (training only)
                else: g, mh = self.motor(inp.float(), mh)
            elif mh is None and getattr(self, "gru_graph", False) and self.training and torch.is_grad_enabled() and inp.is_cuda and inp.dim() == 3 and inp.shape[1] > 8:
                if not hasattr(self, "_gg"): import gru_graph; self._gg = gru_graph.GraphedGRU(self.motor)
                g, mh = self._gg(inp.float()), None                                   # CUDA-graph replay (training only)
            else: g, mh = self.motor(inp.float(), mh)
        if self.training and self.ops_g is not None and g.dim() == 3: self._ops_g = self.ops_g(g.float())     # read by the training loop
        if self.listen is not None: self._g = g                                      # the memory is asked from the speech area's state
        if self.talk_n: self._gm = g; self._tf = feats
        return self.motor_out(g.float()).to(feats.dtype), mh

    def _att_keys(self, ctx):                                                    # keys/values over the letter span (self._amask, (B,T) bool), with where-in-the-word features
        B, T = ctx.shape[:2]; mask = self._amask if self._amask is not None else torch.ones(B, T, dtype=torch.bool, device=ctx.device)
        mask = mask.to(ctx.device); start = mask.float().argmax(1, keepdim=True); rel = (torch.arange(T, device=ctx.device)[None] - start).float() / 32.0
        pos = torch.stack([f(rel * w) for w in (1.0, 2.0, 4.0, 8.0) for f in (torch.sin, torch.cos)], -1)
        return self.t_k(torch.cat([ctx, pos], -1)), self.t_v(ctx), mask

    def _att_read(self, h1, K, V, mask):                                        # h1 (B,T,talk) or (B,talk) -> same leading shape, 256 wide
        one = h1.dim() == 2; q = self.t_q(h1[:, None] if one else h1)
        sc = (q @ K.transpose(-1, -2)) / 128 ** 0.5; sc = sc.masked_fill(~mask[:, None, :], -1e4)
        o = torch.softmax(sc, -1) @ V
        return o[:, 0] if one else o

    def talk_forward(self, prev):                                                # training: (B, T, 40) previous sound frame of the reply (teacher forcing; zeros else) -> (B, T, 40) predicted sound frame
        ctx = torch.tanh(self.t_in(torch.cat([self._gm.float(), self._tf.float()], -1)))
        x = torch.cat([ctx, torch.tanh(self.t_prev(prev.float()))], -1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            h, _ = self.t_gru(x.float())
            if self.talk_att:
                K, V, mask = self._att_keys(ctx.float()); x = torch.cat([x, self._att_read(h, K, V, mask)], -1); h, _ = self.t_gru2(x)
        return self.t_out(h)

    @torch.no_grad()
    def talk_generate(self, gm, tf, steps=None):                                 # free-running: it hears its OWN last frame (feedback loop); gm/tf from a forward pass (B, T, .)
        B, T = gm.shape[:2]; ctx = torch.tanh(self.t_in(torch.cat([gm.float(), tf.float()], -1))); prev = ctx.new_zeros(B, self.t_prev.in_features); h = None; h2 = None; out = []
        if self.talk_att: K, V, mask = self._att_keys(ctx)
        for t in range(T if steps is None else steps):
            x = torch.cat([ctx[:, t], torch.tanh(self.t_prev(prev))], -1)[:, None]
            y, h = self.t_gru(x, h)
            if self.talk_att: x = torch.cat([x, self._att_read(y[:, 0], K, V, mask)[:, None]], -1); y, h2 = self.t_gru2(x, h2)
            prev = self.t_out(y[:, 0])
            if self.talk_vq: prev = self.t_code[prev.argmax(-1)]
            out.append(prev)
        return torch.stack(out, 1)

    # ---- live: moment by moment (identical equations) ----
    def begin(self): pass
    def zero_state(self, B, like):
        z = lambda: like.new_zeros(B, self.C, self.G, self.G, self.G)
        hs = [z() if r == 1 else (z(), z()) for r in self.rates]
        return (hs, like.new_zeros(B, self.C, self.G, self.G), 0, (None, None)), None
    def step(self, state, _, mel_t, fb):
        hs, t = state[0], state[2]; mh = state[3][0] if len(state) > 3 else None; new = []; heard = None
        buf = state[3][4] if (len(state) > 3 and len(state[3]) > 4) else []; td = None
        if self.td_in is not None: td = buf[0] if len(buf) >= self.chunk else mel_t.new_zeros(mel_t.shape[0], self.C * self.G * self.G)
        x = self._input(mel_t, fb, td)
        for li, lay in enumerate(self.layers):
            r = self.rates[li]
            if r == 1:
                a, b = lay.gates(x); h = a * hs[li] + b; new.append(h); x = x + torch.tanh(h)
            else:
                h, acc = hs[li]; acc = acc + x; x = x + torch.tanh(h)             # use the held answer; update only at the end of the window
                if (t + 1) % r == 0: a, b = lay.gates(acc / r); h = a * h + b; acc = torch.zeros_like(acc)
                new.append((h, acc))
            if li == self.hear_at and (self.inner is not None or self.listen is not None or self.hear_area is not None): heard = torch.tanh(x[:, :, :, 0]).flatten(1)
        top = torch.tanh(x.mean(2) if self.mouth_kind == 'mean' else x[:, :, self.G // 2:].mean(2) if self.mouth_kind == 'upper' else x[:, :, -1]); sp = None
        ls = state[3][2] if len(state) > 3 and len(state[3]) > 2 else None
        ha = state[3][3] if len(state) > 3 and len(state[3]) > 3 else None
        if self.motor_n:
            hl = None if heard is None else self.hear_head(heard)
            if self.hear_area is not None and heard is not None:
                more, ha = self.hear_area.step(heard, mel_t[..., :40], self.silence, ha); hl = hl + more.to(hl.dtype)
            sp, mh = self._speech(top.flatten(1)[:, None], fb[:, None], mh, None if hl is None else hl[:, None]); sp = sp[:, 0]
            if self.listen is not None:
                add, ls = self.listen.step(mel_t[..., :40], self.silence, fb, heard.float(), hl.float().softmax(-1)[:, :256], self._g[:, 0], ls); sp = sp + add.to(sp.dtype)
        extra = ((buf + [top.flatten(1)])[-self.chunk:],) if self.td_in is not None else ()
        return (new, top, t + 1, (mh, sp, ls, ha) + extra), None
    def speak_logits(self, state):
        said = self.mouth(state[1].flatten(1))
        return said + state[3][1] if (len(state) > 3 and state[3][1] is not None) else said

    def make_live(self, B=1):
        """Compiled one-moment function for live chat: returns (fn, state0) with fn(state, mel_t, fb) -> (state, logits), or None if this layout needs the plain step()."""
        if any(r != 1 for r in self.rates) or self.motor_n or self.td_in is not None: return None
        wrap = LiveStep(self).eval(); hs0 = torch.zeros(self.L, B, self.C, self.G, self.G, self.G)
        with torch.no_grad():
            tr = torch.jit.trace(wrap, (hs0, torch.zeros(B, 40), torch.full((B,), 257, dtype=torch.long)), check_trace=False)
            tr = torch.jit.freeze(tr.eval()); tr = torch.jit.optimize_for_inference(tr)
        return tr, hs0
