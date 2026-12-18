"""CTM - Continuous 3D Model.

Neurons sit at (x,y,z).  Wiring is sparse and local-in-space (k nearest neighbours) plus a few long-range
shortcuts, with any loop allowed.  Sound enters as a continuous stream of cochlea frames (10 ms steps) on
one face of the volume; text leaves from neurons on the opposite face, one byte every `S` steps, while the
network keeps running.  There is no tokenizer on the input side and no speech-to-text anywhere.

  A  3D positions (learnable) -> edge strength = W_e * exp(-d_e^2 / 2 sigma^2)
  B  leaky continuous-time neurons, per-neuron time constants spanning 10 ms .. ~600 ms
  C  fast Hebbian trace per edge (changes while in use); consolidate() keeps big slow changes, drops small
  D  every neuron attenuates what it receives (gain < 1)
  E  free recurrence over the graph (no layers)
"""
import math, difflib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

BOS, NONE, EOS = 256, 257, 0


class CTM(nn.Module):
    def __init__(self, n=256, n_mel=40, n_in=48, n_fb=16, n_out=64, k_local=16, k_far=4,
                 g=1.1, lam=0.98, plastic=True, seed=0, win_scale=6.0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.n, self.n_in, self.n_fb, self.n_out, self.lam = n, n_in, n_fb, n_out, lam
        self.can_plastic = plastic
        self.plastic = False        # runtime switch: training turns plasticity on once the basics are learned
        n_free = n - n_in - n_fb - n_out
        assert n_free > 0, f"n={n} leaves no free neurons (need n > {n_in + n_fb + n_out})"
        free =torch.randn(n_free, 3, generator=gen)
        free = free / free.norm(dim=1, keepdim=True) * torch.rand(n_free, 1, generator=gen) ** (1 / 3)
        plate = lambda x, k: torch.cat([torch.full((k, 1), x), (torch.rand(k, 2, generator=gen) - 0.5) * 1.2], 1)
        self.register_buffer("in_pos", plate(-1.0, n_in))
        self.register_buffer("end_pos", plate(1.0, n_fb + n_out))          # feedback + output neurons
        self.free_pos = nn.Parameter(free)
        self.register_buffer("dpos", torch.zeros(n_free, 3))              # temporary use-time displacement
        self.in_sl = slice(0, n_in)
        self.fb_sl = slice(n - n_out - n_fb, n - n_out)
        self.out_sl = slice(n - n_out, n)
        # sparse connectivity from the initial geometry
        with torch.no_grad():
            p = self.pos()
            d = torch.cdist(p, p)
            nn_idx = d.topk(k_local, largest=False).indices                 # (n, k_local) incl. self
            far = torch.randint(0, n, (n, k_far), generator=gen)
            src = torch.cat([nn_idx, far], 1)                               # (n, k)
            dst = torch.arange(n)[:, None].expand_as(src)
            self.register_buffer("src", src.reshape(-1).contiguous())
            self.register_buffer("dst", dst.reshape(-1).contiguous())
            de = (p[self.src] - p[self.dst]).norm(dim=1)
            sigma0 = de.view(n, -1)[:, :k_local].median().item()
            Ke = torch.exp(-de ** 2 / (2 * sigma0 ** 2))
            scale = g / math.sqrt((Ke ** 2).view(n, -1).sum(1).mean().item())
        self.E = self.src.numel()
        pm = self.dst >= n - n_out - n_fb                                  # plasticity lives at the output stage
        self.register_buffer("pidx", pm.nonzero().squeeze(1))
        self.Ep = int(self.pidx.numel())
        self.log_sigma = nn.Parameter(torch.tensor(math.log(sigma0)))
        self.W = nn.Parameter(torch.randn(self.E, generator=gen) * scale)
        hi = torch.full((n,), math.log(60.0)); hi[:n_in] = math.log(4.0)    # sensory neurons are fast, deeper ones slow
        self.raw_tau = nn.Parameter(torch.rand(n, generator=gen) * hi)
        self.raw_gain = nn.Parameter(torch.zeros(n))
        self.bias = nn.Parameter(torch.zeros(n))
        self.win = nn.Linear(n_mel, n_in, bias=False)
        self.wvis = nn.Linear(16, n_in, bias=False)                          # a 16-wide 'eye': one row of a 16x16 grid per moment (y = time), into the same input neurons
        with torch.no_grad(): self.wvis.weight.zero_()                      # starts blind: a trained network is unchanged until it learns to use the picture
        with torch.no_grad(): self.win.weight.mul_(win_scale)
        self.emb = nn.Embedding(258, n_fb, padding_idx=NONE)
        self.readout = nn.Linear(n_out, 256)
        self.eta = nn.Parameter(torch.tensor(0.002 if plastic else 0.0), requires_grad=plastic)
        self.register_buffer("silence", torch.zeros(n_mel))               # set from data stats
        self.ckpt = False
        self.k_local, self.w_scale = k_local, scale
        # --- C, "use-time" changes that downtime either keeps or discards:
        self.register_buffer("P", torch.zeros(self.E))                    # slow synaptic trace (effective weight units)
        self.p_rate, self.p_decay = 0.02, 0.98
        self.eta_max, self.h_max = 0.005, 0.02
        self.free_sl = slice(n_in, n - n_fb - n_out)
        self.pred_head = nn.Linear(n_free, n_mel)                         # predictive coding head (training aid)
        self.pred_k, self.want_pred, self.pred = 3, False, None
        self.num_head = nn.Linear(n_free, 64)                              # arithmetic skill, practised without talking: the quantity the state holds before the reply starts
        self.ctc_head = nn.Linear(n_free, 257)                            # streaming comprehension head (training aid): bytes + blank=256
        self.want_ctc, self.ctc, self.ctc_tail = False, None, 40
        # episodic memory (hippocampus-like): a trace of the states while listening that the reply can look back over
        self.use_mem, dm = False, 64
        self.vocab, self.vocab_list = None, []
        self.use_copy = False                                                 # pointer-copy: the reply can lift letters straight from the text it read back
        self.copy_q, self.copy_k, self.copy_kc = nn.Linear(n_out, dm), nn.Linear(n_free, dm), nn.Linear(256, dm, bias=False)
        self.cpos_q, self.cpos_k = nn.Linear(16, dm), nn.Linear(16, dm)
        self.copy_qc, self.copy_kp = nn.Linear(256, dm, bias=False), nn.Linear(256, dm, bias=False)   # induction: 'the letter that follows the one I just wrote'
        with torch.no_grad(): self.copy_qc.weight.zero_(); self.copy_kp.weight.zero_()
        self.copy_g = nn.Linear(n_out, 1)                                   # learned switch: copying on while echoing the question, off while answering
        with torch.no_grad(): self.copy_g.weight.zero_(); self.copy_g.bias.fill_(2.0)
        self.copy_w = nn.Parameter(torch.tensor(3.0))
        self.ind_ans = nn.Parameter(torch.tensor(0.2))                    # how much 'the letter after the one I just wrote' still counts once the question has been echoed and the answer begins
        with torch.no_grad(): self.cpos_q.weight.zero_(); self.cpos_q.bias.zero_(); self.cpos_k.weight.zero_(); self.cpos_k.bias.zero_()
        self.think = 0                                                        # silent thinking steps (no input, no letters) between reading the question and starting to answer
        self.use_inner, self.inner_S, self.inner_max = False, 2, 90   # inner speech: read the recognised text back to itself before answering
        self.mem_q, self.mem_k, self.mem_v = nn.Linear(n_out, dm), nn.Linear(n_free, dm), nn.Linear(n_free, dm)
        self.mem_out = nn.Linear(dm, 256)
        self.pos_k, self.pos_q = nn.Linear(16, dm), nn.Linear(16, dm)    # where in the utterance: frame index for the trace, character index for the reply
        with torch.no_grad(): self.pos_k.weight.zero_(); self.pos_k.bias.zero_(); self.pos_q.weight.zero_(); self.pos_q.bias.zero_()
        self.register_buffer("pfreq", 2 * math.pi / torch.logspace(math.log10(10), math.log10(1500), 8))
        self.chars_to_frames = 6.5
        self.mem_ck, self.mem_cv = nn.Linear(257, dm), nn.Linear(257, dm)   # the memory also stores what was RECOGNISED (letter evidence), not only raw states
        with torch.no_grad():
            for l in (self.mem_ck, self.mem_cv): l.weight.zero_(); l.bias.zero_()
        with torch.no_grad(): self.mem_out.weight.zero_(); self.mem_out.bias.zero_()
        self.track_corr = False                                           # record co-firing statistics this forward
        self._stats = None

    # ---------------------------------------------------------------- geometry / parameters
    def pos(self):
        return torch.cat([self.in_pos, self.free_pos + self.dpos, self.end_pos], 0)

    def edge_weights(self):
        p = self.pos()
        d2 = (p[self.src] - p[self.dst]).pow(2).sum(1)
        K = torch.exp(-d2 / (2 * self.log_sigma.exp() ** 2))
        return self.W * K + self.P, K

    def dmat(self, device, dtype):
        c = getattr(self, "_dmat_cache", None)
        if c is None or c.device != device or c.dtype != dtype:
            c = (self.dst.to(device).unsqueeze(1) == torch.arange(self.n, device=device).unsqueeze(0)).to(dtype)
            self._dmat_cache = c
        return c

    def penc(self, x):                                                    # x: (...,) position in frames -> (...,16) sin/cos code
        a = x[..., None].float() * self.pfreq
        return torch.cat([a.sin(), a.cos()], -1)

    def tau(self): return 1.0 + self.raw_tau.exp()
    def gain(self): return 0.8 + 0.19 * torch.sigmoid(self.raw_gain)

    # ---------------------------------------------------------------- dynamics
    def step(self, v, H, mel_t, fb, w, K, vis_t=None):
        B = v.shape[0]
        I = v.new_zeros(B, self.n)
        I[:, self.in_sl] = self.win(mel_t) + (self.wvis(vis_t) if vis_t is not None else 0)
        I[:, self.fb_sl] = self.emb(fb)
        r = torch.tanh(v)
        rs = r[:, self.src]                                                 # (B,E) presynaptic activity
        msg = rs * w
        if self.plastic: msg = msg.index_add(1, self.pidx, rs[:, self.pidx] * H)
        if v.device.type == "cpu" or self.plastic:
            rec = v.new_zeros(B, self.n).index_add_(1, self.dst, msg)       # E: arbitrary loops
        else:                                                               # accelerators without scatter-add: the same sum as a matrix product
            rec = msg @ self.dmat(v.device, v.dtype)
        v = v + (-v + self.gain() * (rec + I) + self.bias) / self.tau()     # B + D
        if self.plastic:                                                    # C: fast Hebbian trace
            eta = self.eta_max * torch.tanh(self.eta / self.eta_max)          # bounded rate (sign free)
            H = self.lam * H + eta * torch.tanh(v)[:, self.dst[self.pidx]] * rs[:, self.pidx] * K[self.pidx]
            H = self.h_max * torch.tanh(H / self.h_max)                       # bounded trace: no runaway feedback
        return v, H

    def _chunk(self, v, H, mel_c, fb_c, w, K, vis_c=None):
        outs, allr, fst = [], [], []
        for t in range(mel_c.shape[1]):
            v, H = self.step(v, H, mel_c[:, t], fb_c[:, t], w, K, vis_c[:, t] if vis_c is not None else None)
            outs.append(torch.tanh(v[:, self.out_sl]))
            if self.want_pred or self.want_ctc or self.use_mem: fst.append(torch.tanh(v[:, self.free_sl]))
            if self.track_corr: allr.append(torch.tanh(v).detach())
        fs = torch.stack(fst, 1) if (self.want_pred or self.want_ctc or self.use_mem) else torch.zeros(1, device=v.device)
        if self.track_corr:                       # co-firing statistics (sum r, sum r r^T, count)
            R = torch.stack(allr, 1).flatten(0, 1)
            st = (R.sum(0), R.T @ R, torch.tensor(float(R.shape[0]), device=R.device))
        else:
            z = torch.zeros(1, device=v.device); st = (z, z, z)
        return v, H, torch.stack(outs, 1), fs, *st

    def encode(self, mel, chunk=64):
        """Just listen (no reply): returns the final state (B,n) and, if want_pred, the guess of the sound k frames ahead."""
        B, Ta, _ = mel.shape
        w, K = self.edge_weights()
        v = mel.new_zeros(B, self.n)
        H = mel.new_zeros(B, self.Ep if self.plastic else 1)
        fb = torch.full((B, Ta), NONE, device=mel.device)
        fss = []
        for s in range(0, Ta, chunk):
            args = (v, H, mel[:, s:s + chunk], fb[:, s:s + chunk], w, K)
            if self.ckpt and self.training:
                v, H, o, fs, s1, s2, c = checkpoint(self._chunk, *args, use_reentrant=False)
            else:
                v, H, o, fs, s1, s2, c = self._chunk(*args)
            fss.append(fs)
        fsa = torch.cat(fss, 1) if (self.want_pred or self.want_ctc) else None
        pred = self.pred_head(fsa) if self.want_pred else None
        self.ctc = self.ctc_head(fsa) if self.want_ctc else None           # (B,Ta,257) per-frame letter evidence while listening
        return v, pred

    def forward(self, mel, targets, S=4, chunk=64, blind=None, inner=None, tail=None, prev_noise=0.0, prev_tokens=None, vis=None, vis_hold=4, wcode=None):
        """mel: (B,Ta,n_mel) normalised cochlea frames.  targets: (B,L) bytes, -100 = pad. Returns logits (B,L,256).
        inner (optional, (B,Li) bytes, -100 = pad): the transcript that is read back as inner speech between hearing and replying."""
        B, Ta, _ = mel.shape
        L = targets.shape[1]
        Li = inner.shape[1] if inner is not None else 0
        Si = self.inner_S
        if tail is None: tail = self.ctc_tail if inner is not None else 0
        th = self.think if inner is not None else 0
        pre = Ta + tail + Li * Si + th                                     # frames before the reply starts
        T = pre + L * S
        full = torch.cat([mel, self.silence.expand(B, T - Ta, -1)], 1)
        prev = torch.cat([torch.full((B, 1), BOS, device=mel.device), targets[:, :-1]], 1)
        if prev_tokens is not None: prev = prev_tokens                      # scheduled sampling: some previous letters are the network's own guesses
        prev = torch.where(prev < 0, torch.full_like(prev, NONE), prev)
        if prev_noise > 0 and self.training:                               # slips in its own previous letters, so it learns to recover (free-running matches training)
            slip = (torch.rand(prev.shape, device=prev.device) < prev_noise) & (prev < 256)
            prev = torch.where(slip, torch.randint(97, 123, prev.shape, device=prev.device), prev)
        if blind is not None:                                              # these samples get no efference copy:
            prev = torch.where(blind[:, None], torch.full_like(prev, NONE), prev)   # the reply must come from what was heard
        fbs = [torch.full((B, Ta + tail), NONE, device=mel.device)]
        if inner is not None: fbs.append(torch.where(inner < 0, torch.full_like(inner, NONE), inner).repeat_interleave(Si, 1))
        if th: fbs.append(torch.full((B, th), NONE, device=mel.device))
        fbs.append(prev.repeat_interleave(S, 1))
        align = inner is not None and getattr(self, 'align', True)
        if align:                                                          # every sample answers right after ITS OWN read-back (+ thinking), exactly as in generate();
            li = (inner >= 0).sum(1)                                       # padding goes after the answer, never between the question and the answer
            start = Ta + tail + li * Si + th
            fb = torch.full((B, T), NONE, device=mel.device, dtype=torch.long)
            fb[:, Ta + tail: Ta + tail + Li * Si] = torch.where(inner < 0, torch.full_like(inner, NONE), inner).repeat_interleave(Si, 1)
            fb.scatter_(1, start[:, None] + torch.arange(L * S, device=mel.device)[None], prev.repeat_interleave(S, 1))
        else:
            fb = torch.cat(fbs, 1)
        w, K = self.edge_weights()
        v = mel.new_zeros(B, self.n)
        H = mel.new_zeros(B, self.Ep if self.plastic else 1)
        outs, fss, acc = [], [], None
        visf = None
        if vis is not None:                                                # (B,16,16) grids: row r shown for vis_hold moments, from the start of listening
            visf = mel.new_zeros(B, T, 16)
            rows = vis.repeat_interleave(vis_hold, 1)[:, :T]
            visf[:, :rows.shape[1]] = rows
        if wcode is not None and inner is not None:                        # (B,Li,16): a 16-bit code of the word being read back, on the same 16 inputs, while reading it
            visf = mel.new_zeros(B, T, 16) if visf is None else visf
            visf[:, Ta + tail: Ta + tail + Li * Si] += wcode.repeat_interleave(Si, 1)
        for s in range(0, T, chunk):
            args = (v, H, full[:, s:s + chunk], fb[:, s:s + chunk], w, K) + ((visf[:, s:s + chunk],) if visf is not None else ())
            if self.ckpt and self.training:
                v, H, o, fs, s1, s2, c = checkpoint(self._chunk, *args, use_reentrant=False)
            else:
                v, H, o, fs, s1, s2, c = self._chunk(*args)
            outs.append(o); fss.append(fs)
            if v.device.type not in ("cpu", "cuda"): v.detach().abs().sum().item()       # keep the work queue short on drivers that batch commands lazily
            if self.track_corr:
                acc = (s1, s2, c) if acc is None else (acc[0] + s1, acc[1] + s2, acc[2] + c)
        self._stats = acc
        if self.plastic and self.training:                                  # use leaves a slow trace behind
            with torch.no_grad():
                self.P.mul_(self.p_decay).index_add_(0, self.pidx, self.p_rate * H.mean(0))
        outs = torch.cat(outs, 1)                                           # (B,T,n_out)
        if self.want_pred:                                                  # predictive coding: anticipate the sound
            self.pred = self.pred_head(torch.cat(fss, 1)[:, :Ta])           # (B,Ta,n_mel): guess of mel[t + pred_k]
        if self.want_ctc:                                                   # comprehension while listening (+ a short tail), kept on during reply training
            self.ctc = self.ctc_head(torch.cat(fss, 1)[:, :Ta + self.ctc_tail])
        if align:
            emit = start[:, None] + torch.arange(L, device=mel.device)[None] * S + S - 1          # (B,L)
            oe = outs.gather(1, emit[..., None].expand(-1, -1, outs.shape[-1]))
            kmask = torch.arange(Li * Si, device=mel.device)[None] < (li * Si)[:, None]       # keys = this sample's own read-back only
        else:
            emit = pre + torch.arange(L, device=mel.device) * S + S - 1
            oe = outs[:, emit]; kmask = None
            if inner is not None and fss and fss[0].dim() == 3: self.skill_state = torch.cat(fss, 1)[:, pre - 1]
        logits = self.readout(oe)
        if self.use_mem:                                                    # look back over what was heard (or, with inner speech, what was read back)
            if inner is not None:
                mem = torch.cat(fss, 1)[:, Ta + tail: pre - th]
                tt = torch.arange(Li * Si, device=mel.device).float() / Si   # character index of the text being read
                qpos = torch.arange(L, device=mel.device).float()
            else:
                mem = torch.cat(fss, 1)[:, :Ta]
                tt = torch.arange(Ta, device=mel.device)
                qpos = torch.arange(L, device=mel.device) * self.chars_to_frames
            q = self.mem_q(oe) + self.pos_q(self.penc(qpos))[None]
            pc = torch.softmax(self.ctc_head(mem), -1)
            k = self.mem_k(mem) + self.mem_ck(pc) + self.pos_k(self.penc(tt))[None]
            sc = q @ k.transpose(1, 2) / 8.0
            if kmask is not None and inner is not None: sc = sc.masked_fill(~kmask[:, None, :], -1e4)
            att = torch.softmax(sc, -1)
            logits = logits + self.mem_out(att @ (self.mem_v(mem) + self.mem_cv(pc)))
        if self.use_copy and inner is not None:
            src = torch.where(inner < 0, torch.full_like(inner, -1), inner).repeat_interleave(Si, 1)
            logits = logits + self.copy_logits(oe, torch.cat(fss, 1)[:, Ta + tail: pre - th], src,
                                               torch.arange(L, device=mel.device).float(), torch.arange(Li * Si, device=mel.device).float() / Si, qprev=prev,
                                               echo_len=(inner >= 0).sum(1) if getattr(self, 'echo', False) else None, kmask=kmask)
        return logits

    @torch.no_grad()
    def prewire_copy(self, pos=6.0, ind=6.0):
        """Start the copy pointer already doing something sensible (like a reflex a baby has): point at the same place in the text,
        and at the letter after the one just written.  Everything stays learnable, so tasks that need something else can override it."""
        dm = self.cpos_q.weight.shape[0]
        for l in (self.cpos_q, self.cpos_k):
            l.weight.zero_(); l.bias.zero_()
            l.weight[:16, :16] = torch.eye(16) * (pos ** 0.5)
        g = torch.Generator().manual_seed(7)
        R = torch.randn(256, dm, generator=g); R = R / R.norm(dim=1, keepdim=True)
        for l in (self.copy_qc, self.copy_kp): l.weight.copy_(R.T * ((ind * 8) ** 0.5))

    def copy_logits(self, o, mem, src, qpos, kpos, qprev=None, echo_len=None, kmask=None):
        """o (B,L,n_out) reply-neuron states, mem (B,F,n_free) read-back states, src (B,F) the byte read at each frame (-1 none),
        qprev (B,L) the byte just written (or <0 / >255 for none) -> (B,L,256): attention over the read-back letters, summed as a letter distribution."""
        Si = self.inner_S
        oh = (src.clamp(min=0).unsqueeze(-1) == torch.arange(256, device=src.device)).float() * (src >= 0).unsqueeze(-1).float()
        srcp = torch.cat([torch.full_like(src[:, :Si], -1), src[:, :-Si]], 1)
        ohp = (srcp.clamp(min=0).unsqueeze(-1) == torch.arange(256, device=srcp.device)).float() * (srcp >= 0).unsqueeze(-1).float()
        q = self.copy_q(o) + self.cpos_q(self.penc(qpos))[None]
        if qprev is not None:
            ok = ((qprev >= 0) & (qprev < 256)).unsqueeze(-1).float()
            ind = self.copy_qc((qprev.clamp(0, 255).unsqueeze(-1) == torch.arange(256, device=qprev.device)).float() * ok)
            if echo_len is not None:                                     # phase: still echoing the question (full induction) or answering (reduced)
                echoing = (qpos.view(1, -1) < echo_len.view(-1, 1)).float().unsqueeze(-1)
                ind = ind * (echoing + (1 - echoing) * self.ind_ans)
            q = q + ind
        k = self.copy_k(mem) + self.copy_kc(oh) + self.copy_kp(ohp) + self.cpos_k(self.penc(kpos))[None]
        score = q @ k.transpose(1, 2) / 8.0
        if echo_len is not None:                                         # once answering, the end-of-question marker ' =' is no longer something to copy
            answering = (qpos.view(1, -1) >= echo_len.view(-1, 1)).unsqueeze(-1)
            marker = (kpos.view(1, 1, -1) >= (echo_len.view(-1, 1, 1) - 2)) & (kpos.view(1, 1, -1) < echo_len.view(-1, 1, 1))
            score = score.masked_fill(answering & marker, -1e4)
        if kmask is not None: score = score.masked_fill(~kmask[:, None, :], -1e4)
        att = torch.softmax(score, -1)
        return self.copy_w * torch.sigmoid(self.copy_g(o)) * (att @ oh)

    @torch.no_grad()
    def transcribe(self, mel):
        """What the network recognises in (1,Ta,n_mel) of sound: bytes."""
        w, K = self.edge_weights()
        v = mel.new_zeros(1, self.n); H = mel.new_zeros(1, self.Ep if self.plastic else 1)
        none = torch.full((1,), NONE, device=mel.device); fs = []
        for t in range(mel.shape[1] + self.ctc_tail):
            v, H = self.step(v, H, mel[:, t] if t < mel.shape[1] else self.silence[None], none, w, K)
            fs.append(torch.tanh(v[:, self.free_sl]))
        return bytes(self.greedy_text(self.ctc_head(torch.stack(fs, 1))[0]) + ([32, 61] if getattr(self, 'echo', False) else []))

    def greedy_text(self, logp_frames):
        """CTC greedy decode of (T,257) letter evidence into a byte list."""
        best = logp_frames.argmax(-1).tolist(); s, prev = [], 256
        for c in best:
            if c != prev and c != 256: s.append(c)
            prev = c
        if getattr(self, "vocab", None):                                  # word memory: snap near-miss words to the closest known word
            ws = []
            for wd in bytes(s).decode("latin1").split():
                c = wd if wd in self.vocab else (difflib.get_close_matches(wd, self.vocab_list, 1, 0.6) or [wd])[0]
                ws.append(c)
            s = list(" ".join(ws).encode("latin1"))
        return s[: self.inner_max]

    @torch.no_grad()
    def generate(self, mel, max_len=40, S=None, text=None, force=None):
        S = S or getattr(self, 'reply_S', 4)
        """Hear one utterance (1,Ta,n_mel), then reply in text. Own output is fed back as the next input.
        With inner speech the network first writes out what it recognised (a short silent tail lets the last word finish), reads it back
        to itself one letter at a time, and answers from that.  `text` (bytes) overrides the recognised transcript (for tests)."""
        w, K = self.edge_weights()
        v = mel.new_zeros(1, self.n)
        H = mel.new_zeros(1, self.Ep if self.plastic else 1)
        none = torch.full((1,), NONE, device=mel.device)
        heard = []
        frames = list(mel[0].unbind(0)) + ([self.silence] * self.ctc_tail if self.use_inner else [])
        for t in range(len(frames)):
            v, H = self.step(v, H, frames[t][None], none, w, K)
            if self.use_mem or self.use_inner: heard.append(torch.tanh(v[:, self.free_sl]))
        if self.use_inner:
            txt = list(text) if text is not None else self.greedy_text(self.ctc_head(torch.stack(heard, 1))[0])
            if getattr(self, 'echo', False): txt = txt[: self.inner_max - 2] + [32, 61]      # end of utterance: ' ='
            self.last_heard = bytes(txt).decode("latin1")
            inn = []
            for c in txt or [None]:
                for _ in range(self.inner_S):
                    v, H = self.step(v, H, self.silence[None], torch.full((1,), NONE if c is None else c, device=mel.device), w, K)
                    inn.append(torch.tanh(v[:, self.free_sl]))
            for _ in range(self.think): v, H = self.step(v, H, self.silence[None].expand(v.shape[0], -1), torch.full((v.shape[0],), NONE, device=mel.device), w, K)
            memf = torch.stack(inn, 1); kpos = torch.arange(memf.shape[1], device=mel.device).float() / self.inner_S; qscale = 1.0
            srcb = torch.tensor([c for c in (txt or [-1]) for _ in range(self.inner_S)], device=mel.device)[None]
        elif self.use_mem:
            memf = torch.stack(heard, 1); kpos = torch.arange(memf.shape[1], device=mel.device); qscale = self.chars_to_frames
        if self.use_mem:
            pc = torch.softmax(self.ctc_head(memf), -1)
            mk = self.mem_k(memf) + self.mem_ck(pc) + self.pos_k(self.penc(kpos))[None]; mv = self.mem_v(memf) + self.mem_cv(pc)
        out, last = [], torch.full((1,), BOS, device=mel.device)
        for ci in range(max_len):
            for _ in range(S):
                v, H = self.step(v, H, self.silence[None], last, w, K)
            o = torch.tanh(v[:, self.out_sl]); lg = self.readout(o)
            if self.use_copy and self.use_inner: lg = lg + self.copy_logits(o[:, None], memf, srcb, torch.tensor([float(ci)], device=o.device), kpos, qprev=last[:, None],
                                                                                  echo_len=torch.tensor([len(txt)], device=o.device) if getattr(self, 'echo', False) else None).squeeze(1)
            if self.use_mem: lg = lg + self.mem_out(torch.softmax((self.mem_q(o) + self.pos_q(self.penc(torch.tensor(float(ci) * qscale, device=o.device))))[:, None] @ mk.transpose(1, 2) / 8.0, -1) @ mv).squeeze(1)
            if force is not None:                                           # test hook: feed the true letters, return what would have been chosen
                out.append(int(lg.argmax(1)))
                if ci + 1 >= len(force): break
                last = torch.full((1,), int(force[ci]), device=mel.device); self._flogits = getattr(self, "_flogits", []) + [lg.clone()]; continue
            c = lg.argmax(1)
            if getattr(self, 'no_repeat', 0) and len(out) >= self.no_repeat:          # decoding guard: never write the same stretch of letters twice (stops loops)
                hist = bytes(out)
                for _ in range(6):
                    if c.item() == EOS or bytes(out[-(self.no_repeat - 1):] + [c.item()]) not in hist[:-1]: break
                    lg = lg.clone(); lg[0, c.item()] = -1e9; c = lg.argmax(1)
            if c.item() == EOS: break
            out.append(c.item()); last = c
        if force is not None: return bytes(out).decode("latin1", "replace")
        return bytes(out).decode("latin1")

    @torch.no_grad()
    def generate_beam(self, mel, max_len=40, S=None, text=None, beam=6, alpha=0.0):
        """Like generate() but keeps `beam` candidate replies (batched through the same network) and returns the one with the best total
        letter log-probability (length term alpha).  Fixes single-letter slips that greedy decoding then drags along."""
        S = S or getattr(self, 'reply_S', 4); Bm = beam
        w, K = self.edge_weights(); dev = mel.device
        v = mel.new_zeros(1, self.n); H = mel.new_zeros(1, self.Ep if self.plastic else 1)
        none = torch.full((1,), NONE, device=dev); heard = []
        frames = list(mel[0].unbind(0)) + ([self.silence] * self.ctc_tail if self.use_inner else [])
        for t in range(len(frames)):
            v, H = self.step(v, H, frames[t][None], none, w, K)
            if self.use_mem or self.use_inner: heard.append(torch.tanh(v[:, self.free_sl]))
        txt = []
        if self.use_inner:
            txt = list(text) if text is not None else self.greedy_text(self.ctc_head(torch.stack(heard, 1))[0])
            if getattr(self, 'echo', False): txt = txt[: self.inner_max - 2] + [32, 61]
            self.last_heard = bytes(txt).decode("latin1"); inn = []
            for c in txt or [None]:
                for _ in range(self.inner_S):
                    v, H = self.step(v, H, self.silence[None], torch.full((1,), NONE if c is None else c, device=dev), w, K)
                    inn.append(torch.tanh(v[:, self.free_sl]))
            for _ in range(self.think): v, H = self.step(v, H, self.silence[None].expand(v.shape[0], -1), torch.full((v.shape[0],), NONE, device=mel.device), w, K)
            memf = torch.stack(inn, 1); kpos = torch.arange(memf.shape[1], device=dev).float() / self.inner_S; qscale = 1.0
            srcb = torch.tensor([c for c in (txt or [-1]) for _ in range(self.inner_S)], device=dev)[None]
        elif self.use_mem:
            memf = torch.stack(heard, 1); kpos = torch.arange(memf.shape[1], device=dev); qscale = self.chars_to_frames
        if self.use_mem:
            pc = torch.softmax(self.ctc_head(memf), -1)
            mk = self.mem_k(memf) + self.mem_ck(pc) + self.pos_k(self.penc(kpos))[None]; mv = self.mem_v(memf) + self.mem_cv(pc)
            mk, mv = mk.expand(Bm, -1, -1), mv.expand(Bm, -1, -1)
        if self.use_inner: memf, srcb = memf.expand(Bm, -1, -1), srcb.expand(Bm, -1)
        v, H = v.expand(Bm, -1).contiguous(), H.expand(Bm, -1).contiguous()
        seqs = [[] for _ in range(Bm)]; score = torch.full((Bm,), -1e9, device=dev); score[0] = 0.0
        last = torch.full((Bm,), BOS, device=dev); done = []
        for ci in range(max_len):
            for _ in range(S): v, H = self.step(v, H, self.silence[None].expand(Bm, -1), last, w, K)
            o = torch.tanh(v[:, self.out_sl]); lg = self.readout(o)
            if self.use_copy and self.use_inner:
                lg = lg + self.copy_logits(o[:, None], memf, srcb, torch.tensor([float(ci)], device=dev), kpos, qprev=last[:, None],
                                           echo_len=torch.tensor([len(txt)], device=dev) if getattr(self, 'echo', False) else None).squeeze(1)
            if self.use_mem: lg = lg + self.mem_out(torch.softmax((self.mem_q(o) + self.pos_q(self.penc(torch.tensor(float(ci) * qscale, device=dev))))[:, None] @ mk.transpose(1, 2) / 8.0, -1) @ mv).squeeze(1)
            lp = torch.log_softmax(lg, -1)
            tot = (score[:, None] + lp).reshape(-1)
            top = tot.topk(Bm * 2)
            keep, newseq, newsc, newtok = [], [], [], []
            for sc, ix in zip(top.values.tolist(), top.indices.tolist()):
                b, c = divmod(ix, 256)
                if c == EOS:
                    if sc > -1e8: done.append((sc / ((len(seqs[b]) + 1) ** alpha if alpha else 1.0), seqs[b]))
                    continue
                if len(keep) < Bm: keep.append(b); newseq.append(seqs[b] + [c]); newsc.append(sc); newtok.append(c)
            if not keep: break
            while len(keep) < Bm: keep.append(keep[0]); newseq.append(newseq[0]); newsc.append(-1e9); newtok.append(newtok[0])
            idx = torch.tensor(keep, device=dev); v, H = v[idx], H[idx]
            seqs, score, last = newseq, torch.tensor(newsc, device=dev), torch.tensor(newtok, device=dev)
            if done and max(d[0] for d in done) > score.max().item() * (1.0 if not alpha else 1.0) + 0 and ci > 8: break
        for b in range(Bm):
            if score[b] > -1e8: done.append((score[b].item() / (max(len(seqs[b]), 1) ** alpha if alpha else 1.0), seqs[b]))
        best = max(done, key=lambda d: d[0])[1]
        return bytes(best).decode("latin1")

    # ---------------------------------------------------------------- brain-like structure change
    @torch.no_grad()
    def correlation(self):
        """(n,n) correlation of neuron activity from the last forward with track_corr=True."""
        s1, s2, c = self._stats
        m = s1 / c
        cov = s2 / c - m[:, None] * m[None, :]
        sd = cov.diagonal().clamp_min(1e-6).sqrt()
        return cov / (sd[:, None] * sd[None, :])

    @torch.no_grad()
    def move_neurons(self, eta=0.02, d_min=0.1, radius=1.3):
        """Neurons that fire together drift together (and so wire together more strongly, since
        edge strength falls off with distance); anti-correlated ones drift apart; a short-range
        repulsion stops collapse.  Moves `dpos` (temporary) - sleep() decides what stays."""
        rho = self.correlation()
        re = rho[self.dst, self.src]                                        # (E,)
        u = self.pos()[self.src] - self.pos()[self.dst]
        d = u.norm(dim=1, keepdim=True)
        unit = torch.where(d > 1e-4, u / d.clamp_min(1e-4), torch.zeros_like(u))
        push = F.relu(d_min - d) / d_min                                    # >0 only if too close
        f = re[:, None] * unit - 2.0 * push * unit                          # force toward src on dst (rho=1 pair settles at d_min/2)
        disp = torch.zeros(self.n, 3, device=u.device)
        disp.index_add_(0, self.dst, f).index_add_(0, self.src, -f)
        deg = torch.zeros(self.n, device=u.device).index_add_(0, self.dst, torch.ones_like(d[:, 0])) * 2 + 1
        disp = disp / deg[:, None]
        fs = slice(self.n_in, self.n - self.n_fb - self.n_out)
        self.dpos += eta * disp[fs]
        p = self.free_pos + self.dpos                                       # keep inside the head
        p = p * (radius / p.norm(dim=1, keepdim=True).clamp_min(radius))
        self.dpos.copy_(p - self.free_pos)
        return rho

    @staticmethod
    def _keep_top(x, frac):
        mag = x.abs().flatten()
        k = max(1, int(frac * mag.numel()))
        theta = mag.kthvalue(mag.numel() - k + 1).values
        return x * (x.abs() >= theta)

    @torch.no_grad()
    def rewire(self, rho, frac=0.05):
        """Synaptic turnover: in every neuron, drop its weakest local inputs and grow new ones from
        nearby neurons it fires with.  Returns bool mask of edges that were replaced."""
        n, kl = self.n, self.k_local
        K_all = self.src.numel() // n
        w, _ = self.edge_weights()
        S = self.src.view(n, K_all).clone()
        m = max(1, int(frac * kl))
        weak = w.abs().view(n, K_all)[:, :kl].topk(m, largest=False).indices          # (n,m)
        p = self.pos()
        cand = torch.cdist(p, p).topk(2 * kl, largest=False).indices                    # (n,2kl) closest now
        exists = (cand[:, :, None] == S[:, None, :]).any(2)
        score = rho.gather(1, cand).abs() + 1e-3 * torch.rand_like(exists.float())
        score = score.masked_fill(exists, -1.0)
        top = score.topk(m, dim=1)
        new = cand.gather(1, top.indices)
        ok = top.values > -0.5                                                          # skip if no free candidate
        rows = torch.arange(n, device=S.device)[:, None].expand(n, m)
        changed = torch.zeros(n, K_all, dtype=torch.bool, device=S.device)
        changed[rows[ok], weak[ok]] = True
        S[rows[ok], weak[ok]] = new[ok]
        self.src.copy_(S.reshape(-1))
        ch = changed.reshape(-1)
        self.W[ch] = torch.randn(int(ch.sum()), device=self.W.device) * 0.3 * self.w_scale
        self.P[ch] = 0
        return ch

    @torch.no_grad()
    def sleep(self, keep_w=0.1, keep_pos=0.3, rewire_frac=0.05, rho=None):
        """Downtime.  Large use-time changes are kept (merged into permanent parameters); small
        ones are erased.  Then synaptic turnover.  Returns info for logging."""
        _, K = self.edge_weights()
        P = self._keep_top(self.P, keep_w)
        self.W.add_(P / K.clamp_min(1e-3)).clamp_(-3, 3)                    # slow trace -> long-term weight
        self.P.zero_()
        dp = self._keep_top(self.dpos.norm(dim=1), keep_pos)                 # per-neuron displacement size
        keep = (dp > 0).float()[:, None]
        self.free_pos.add_(self.dpos * keep)
        moved = (self.dpos * keep).norm(dim=1).mean().item()
        self.dpos.zero_()
        changed = self.rewire(rho, rewire_frac) if rho is not None else None
        return dict(merged_w=float(P.abs().sum() / (self.W.abs().sum() + 1e-9)), pos_shift=moved,
                    rewired=0 if changed is None else int(changed.sum()), changed=changed)
