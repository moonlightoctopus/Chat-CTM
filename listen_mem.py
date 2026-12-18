"""LISTENING MEMORY (2026-12-07).  The speech area had no way to look BACK at what it had heard: everything had to be carried forward in its running state, so it learned
practised words by heart and could not repeat a new one.  This gives it a short-term store of the sound it heard since it last spoke, and it learns WHERE in that store to
look while it speaks (attention).  What is stored: the hearing layer's activity, the hearing head's letter guess and the raw ear input, one entry per moment that had sound.
Its own speech ends a "turn": the next sound starts a fresh span.  The new output is zero at first, so a warm-started brain behaves exactly as before.

forward() = whole time line at once (training); step() = one moment at a time (live).  Same equations."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

NONE = 257            # own-letter input when it is not speaking (stream.NONE)
THR = 0.4             # a moment "has sound" when the bands average this far above silence (noise floor stays under .2, speech sits around 2)
HANG = 4              # ... and for this many moments after (the brain's answer to a sound trails it a little)
SPAN = 512            # live: how many past moments the store holds
RSPAN = 512           # live, recall store: how many moments WITH SOUND it keeps (about 10 s of speech)
NPOS = 16             # position code: sines/cosines of "sound moments since this turn began"
GUIDE_WIDTH = 4.0     # the looking aid: how close (in sound moments) counts as the right spot
KC = 9                # each entry also describes the few moments before it


class ListenMem(nn.Module):
    def __init__(self, heard_dim, h_dim, n_mel=40, d=128, heads=4, dh=64, post=256, ptr=0, look2=False, recall=False, episode=False, recency=False):
        super().__init__()
        self.heads, self.dh, self.d, self.ptr, self.look2 = heads, dh, d, ptr, look2
        if look2:   # A SECOND LOOK, before the main one: first find a clue in what it heard (its sound and WHERE it was), then let that steer where the main look goes
            self.find_q = nn.Linear(h_dim, 2 * dh); self.find_k = nn.Linear(d, 2 * dh); self.find_v = nn.Linear(d, 2 * dh)
            self.find_pk = nn.Linear(2 * NPOS, 2 * dh, bias=False); self.find_pv = nn.Linear(2 * NPOS, 2 * dh, bias=False)
            self.steer = nn.Linear(2 * dh + h_dim, 192); self.steer2 = nn.Linear(192, heads * dh)
            nn.init.zeros_(self.steer2.weight); nn.init.zeros_(self.steer2.bias)      # no effect at first: a model with one look carries on unchanged
        if ptr:     # POINTER heads: also drawn to a spot that starts somewhere in the heard sound and moves forward as it speaks (learned start, speed and width)
            self.adv = nn.Linear(h_dim, 2); nn.init.zeros_(self.adv.weight)
            with torch.no_grad(): self.adv.bias.copy_(torch.tensor([2.0, 1.5]))        # start: about 14 sound-moments in; speed: about 1.7 per speaking moment
            self.width = nn.Parameter(torch.full((ptr,), math.log(5.0)))
        self.val_in = nn.Linear(heard_dim + 256 + n_mel, d)
        self.ctx = nn.Conv1d(d, d, KC, groups=d)
        self.mix = nn.Linear(d, d)
        self.wk = nn.Linear(d, heads * dh); self.wv = nn.Linear(d, heads * dh)
        self.wp = nn.Linear(2 * NPOS, heads * dh, bias=False)
        self.wq = nn.Linear(h_dim, heads * dh); self.qp = nn.Linear(h_dim, 128)
        self.post = nn.GRU(128 + heads * dh, post, batch_first=True)
        self.out = nn.Linear(post, 257)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.recall = recall
        self.gated, self.wide = recall in (2, 4), int(recall) >= 3
        if recall:
            self.rc_q = nn.Linear(h_dim, dh); self.rc_k = nn.Linear(d, dh); self.rc_v = nn.Linear(d, dh)
            self.rc_pk = nn.Linear(2 * NPOS, dh, bias=False); self.rc_pv = nn.Linear(2 * NPOS, dh, bias=False)
            self.rc_out = nn.Linear(dh, 128 + heads * dh)
            nn.init.zeros_(self.rc_out.weight); nn.init.zeros_(self.rc_out.bias)    # no effect at first: a warm-started brain behaves exactly as before
        if self.wide:                                                               # several-head reader of old sounds through the within-turn keys / values; no effect at first
            self.rw_q = nn.Linear(h_dim, heads * dh); self.rw_out = nn.Linear(heads * dh, 128 + heads * dh)
            nn.init.zeros_(self.rw_out.weight); nn.init.zeros_(self.rw_out.bias)
        if self.gated:                                                             # RETRIEVAL GATE (prefrontal control): the speech area decides when to use what was recalled; starts almost fully open
            self.rc_gate = nn.Linear(h_dim, 1); nn.init.zeros_(self.rc_gate.weight); nn.init.constant_(self.rc_gate.bias, 4.0)
        self.episode = bool(episode) and bool(recall); self.match = self.episode and int(episode) == 2
        if self.episode:    # SENTENCE CUE (hippocampal index + pattern completion): each stored moment also answers for what its WHOLE sentence contained;
            self.rc_ep_in = nn.Linear(d, dh)                                  # the sentence pattern = strongest features over the sentence's sounds
            self.rc_ep_q = nn.Linear(h_dim, dh)                              # asked for by the speech area AND by the sentence heard last
            for p_ in (self.rc_ep_q.weight, self.rc_ep_q.bias): nn.init.zeros_(p_)
            if self.match: self.rc_ep_gain = nn.Parameter(torch.tensor(3.0))  # BUILT-IN matching (CA3 overlap): only its strength is learned
            else: self.rc_ep_cue = nn.Linear(dh, dh, bias=False); nn.init.zeros_(self.rc_ep_cue.weight)         # learned matching: no effect at first
        self.recency = bool(recency) and bool(recall)
        if self.recency:    # NEWNESS (temporal context): how many sentences ago each stored moment was heard; the speech area says how much that matters now (nothing at first)
            self.rc_age = nn.Linear(h_dim, 1)
            for p_ in (self.rc_age.weight, self.rc_age.bias): nn.init.zeros_(p_)
        self.register_buffer("freq", torch.exp(torch.linspace(0.0, -math.log(200.0), NPOS)), persistent=False)

    def _pos(self, c):                                                      # (...) sound-clock -> (..., 2*NPOS)
        a = c.float()[..., None] * self.freq
        return torch.cat([a.sin(), a.cos()], -1)

    def _prior(self, mask, clock, where):
        """allowed (B,1,t,s) + clock of every entry (B,s; entry 0 = the empty one) + pointer (B,t) -> additive attention mask (B,heads,t,s)"""
        wid = self.width.exp().clamp(1.0, 60.0)
        near = -0.5 * ((clock[:, None, None, :] - where[:, None, :, None]) / wid[None, :, None, None]) ** 2
        near = torch.cat([near.new_full((*near.shape[:3], 1), -8.0), near[..., 1:]], -1)
        add = torch.cat([near, near.new_zeros(near.shape[0], self.heads - self.ptr, *near.shape[2:])], 1)
        return add.masked_fill(~mask, float("-inf"))

    def _guide(self, q, k, allowed, clock):
        """LOOKING training aid for head 0: self.guide = (stream, moment, fraction) rows saying where in the sound (0 = start, 1 = end) the letter it is about to say was heard.
        q (B,t,dh), k (B,s,dh), allowed (B,t,s), clock (B,s) -> mean -log(attention that falls near that spot)"""
        ib, it, frac = self.guide
        if len(ib) == 0: return q.new_zeros(()).float()
        sc = (q.float() @ k.float().transpose(-1, -2))[ib, it] / math.sqrt(self.dh)
        ok = allowed[ib, it]; c = clock[ib]
        logp = sc.masked_fill(~ok, float("-inf")).log_softmax(-1)
        spot = frac * (c.masked_fill(~ok, -1.0).amax(-1) + 1.0) - 0.5
        near = -0.5 * ((c - spot[:, None]) / GUIDE_WIDTH) ** 2
        near = torch.cat([near.new_full((len(ib), 1), -30.0), near[:, 1:]], 1)
        row = -torch.logsumexp((logp + near).masked_fill(~ok, float("-inf")), -1)
        use = ok[:, 1:].any(-1).float()
        return (row * use).sum() / use.sum().clamp(min=1.0)

    def _steer(self, h1, ka, va, mask):
        """h1 (B,t,h), find keys/values (B,s,2*dh), allowed (B,1,t,s) -> what to add to the main query (B,t,heads*dh)"""
        B, T = h1.shape[:2]; two = lambda x: x.view(B, x.shape[1], 2, self.dh).transpose(1, 2)
        q = self.find_q(h1)
        got = F.scaled_dot_product_attention(two(q), two(ka.to(q.dtype)), two(va.to(q.dtype)), attn_mask=mask).transpose(1, 2).reshape(B, T, -1)
        return self.steer2(torch.tanh(self.steer(torch.cat([got, h1.to(got.dtype)], -1))))

    def _entry(self, mel, sil, heard, p):
        return torch.tanh(self.val_in(torch.cat([heard, 3.0 * p.to(heard.dtype), (mel - sil).to(heard.dtype)], -1)))

    def forward(self, mel, sil, fb, heard, p, h1):
        """mel (B,T,40) ear input, sil (40,), fb (B,T) own letters, heard (B,T,H), p (B,T,256) letter guess, h1 (B,T,h_dim) speech-area state -> (B,T,257) to add to the mouth"""
        B, T = fb.shape; heard = heard.float()
        loud = ((mel - sil).float().mean(-1) > THR).float()
        sound = (F.max_pool1d(F.pad(loud[:, None], (HANG, 0)), HANG + 1, 1)[:, 0] > 0) & (fb == NONE)
        spoke = (fb != NONE).long().cumsum(1)                               # grows only while it speaks: sound moments with the same value belong to the same turn
        cur = torch.where(sound, spoke, spoke.new_full((), -1)).cummax(1).values                       # turn of the latest sound so far (-1: none yet)
        prev = F.pad(cur[:, :-1], (1, 0), value=-1)
        cs = sound.long().cumsum(1)
        base = torch.where(sound & (spoke != prev), cs - 1, cs.new_zeros(())).cummax(1).values
        clock = (cs - 1 - base).clamp(min=0)
        v = self._entry(mel, sil, heard, p)
        c = self.ctx(F.pad(v.transpose(1, 2), (KC - 1, 0))).transpose(1, 2)
        v = v + torch.tanh(self.mix(c))
        k = self.wk(v) + self.wp(self._pos(clock).to(v.dtype)); val = self.wv(v)
        q = self.wq(h1.to(v.dtype))
        causal = torch.ones(T, T, dtype=torch.bool, device=fb.device).tril()
        mask = causal[None] & sound[:, None, :] & (spoke[:, None, :] == cur[:, :, None])               # (B, t, s)
        mask = torch.cat([~mask.any(-1, keepdim=True), mask], -1)[:, None]   # the empty entry only while there is nothing to look at (with it always open it learned to look THERE and ignore the memory)
        if self.ptr:
            a = self.adv(h1.float())
            start = 7.0 * F.softplus(a[..., 0]); acc = (F.softplus(a[..., 1]) * (fb != NONE)).cumsum(1)
            fresh = cur != prev
            acc0 = torch.where(fresh, acc, acc.new_zeros(())).cummax(1).values       # (acc only grows, so cummax = the value at the latest turn start)
            where = start + acc - acc0                                      # (B, t)
            mask = self._prior(mask, F.pad(clock.float(), (1, 0)), where)
        z = k.new_zeros(B, 1, k.shape[-1]); k = torch.cat([z, k], 1); val = torch.cat([z, val], 1)
        if self.look2:
            ps = self._pos(clock).to(v.dtype); za = k.new_zeros(B, 1, 2 * self.dh)
            ka = torch.cat([za, (self.find_k(v) + self.find_pk(ps)).to(za.dtype)], 1); va = torch.cat([za, (self.find_v(v) + self.find_pv(ps)).to(za.dtype)], 1)
            q = q + self._steer(h1.to(v.dtype), ka, va, mask).to(q.dtype)
        split = lambda x: x.view(B, x.shape[1], self.heads, self.dh).transpose(1, 2)
        self.guide_loss = None
        if getattr(self, "guide", None) is not None: self.guide_loss = self._guide(split(q)[:, 0], split(k)[:, 0], mask[:, 0], F.pad(clock.float(), (1, 0)))
        got = F.scaled_dot_product_attention(split(q), split(k.to(q.dtype)), split(val.to(q.dtype)), attn_mask=mask.to(q.dtype) if self.ptr else mask)
        if getattr(self, "keep", False):                                    # for inspection / training aids: where it looked (B, heads, t, s) (s = 0 is the empty entry) + each entry's clock
            sc = split(q) @ split(k.to(q.dtype)).transpose(-1, -2) / math.sqrt(self.dh)
            sc = sc + mask.to(sc.dtype) if self.ptr else sc.masked_fill(~mask, float("-inf"))
            self.last_att, self.last_clock = sc.float().softmax(-1), F.pad(clock.float(), (1, 0))
        got = got.transpose(1, 2).reshape(B, T, -1)
        x = torch.cat([torch.tanh(self.qp(h1.to(v.dtype))), got.to(v.dtype)], -1)
        if self.recall: x = x + self._recall(v, clock, sound, spoke, cur, h1, causal, k[:, 1:], val[:, 1:]).to(x.dtype)
        with torch.autocast(device_type=fb.device.type, enabled=False):
            g, _ = self.post(x.float())
        return self.out(g)

    # ---- HIPPOCAMPUS (BRAIN.md, --recall_mem): what was heard in EARLIER turns stays findable.  The memory above is wiped whenever it speaks; this one is not. ----
    def _recall(self, v, clock, sound, spoke, cur, h1, causal, kw=None, vw=None):
        """whole time line: v (B,T,d) entries, h1 (B,T,h) speech-area state -> (B,T,post input) to add"""
        B, T = spoke.shape
        ps = self._pos(clock).to(v.dtype)
        k = self.rc_k(v) + self.rc_pk(ps); val = self.rc_v(v) + self.rc_pv(ps)
        old = causal[None] & sound[:, None, :] & (spoke[:, None, :] < cur[:, :, None])             # (B, t, s): sound of a turn before the one it is in
        mask = torch.cat([~old.any(-1, keepdim=True), old], -1)[:, None]
        z = k.new_zeros(B, 1, self.dh); k = torch.cat([z, k], 1); val = torch.cat([z, val], 1)
        q = self.rc_q(h1.to(v.dtype))
        bias = None; amask = mask
        if self.episode:
            bias = self._sentence_bias(v, sound, spoke, cur, h1)                  # (B, t, 1 + s)
        if self.recency:
            prev_ = F.pad(cur[:, :-1], (1, 0), value=-1); tid_ = (sound & (spoke != prev_)).long().cumsum(1) - 1        # sentence number of the latest sound
            age_ = (tid_[:, :, None] - tid_[:, None, :]).clamp(min=0).float()                                            # (B, t, s)
            new_ = F.pad(-torch.log1p(age_) * self.rc_age(h1.to(v.dtype)).float(), (1, 0))
            bias = new_ if bias is None else bias + new_
        if bias is not None:
            amask = torch.where(mask, bias[:, None].to(q.dtype), bias.new_full((), float("-inf")).to(q.dtype))
        got = F.scaled_dot_product_attention(q[:, None], k[:, None].to(q.dtype), val[:, None].to(q.dtype), attn_mask=amask)[:, 0]
        self.rguide_loss = None
        if getattr(self, "rguide", None) is not None: self.rguide_loss = self._rguide(q, k, mask[:, 0], bias)
        out = self.rc_out(got.to(v.dtype))
        if self.wide:
            zw = kw.new_zeros(B, 1, kw.shape[-1]); qw = self.rw_q(h1.to(v.dtype))
            split = lambda x: x.view(B, x.shape[1], self.heads, self.dh).transpose(1, 2)
            gw = F.scaled_dot_product_attention(split(qw), split(torch.cat([zw, kw], 1).to(qw.dtype)), split(torch.cat([zw, vw], 1).to(qw.dtype)), attn_mask=amask)
            out = out + self.rw_out(gw.transpose(1, 2).reshape(B, T, -1).to(v.dtype)).to(out.dtype)
            if self.rguide_loss is not None:                                          # looking aid for its first head too (only its own query learns from this)
                self.rguide_loss = self.rguide_loss + self._rguide(qw[..., :self.dh], torch.cat([zw, kw], 1)[..., :self.dh].detach(), mask[:, 0], bias)
        return out * torch.sigmoid(self.rc_gate(h1.to(v.dtype))) if self.gated else out

    def _sentence_bias(self, v, sound, spoke, cur, h1):
        """how well the sentence each past moment came from matches what is asked for now: (B, t, 1 + s), added to the attention scores (column 0 = empty entry)"""
        B, T = spoke.shape
        prev = F.pad(cur[:, :-1], (1, 0), value=-1)
        tid = (sound & (spoke != prev)).long().cumsum(1) - 1                        # sentence number of the latest sound (-1: none yet)
        ep = torch.tanh(self.rc_ep_in(v)).float()
        x = torch.where(sound[..., None], ep, ep.new_full((), -1.0))
        n = int(tid.max().item()) + 1 if T else 0; n = max(n, 1)
        stored = x.new_full((B, n, self.dh), -1.0).scatter_reduce(1, tid.clamp(min=0)[..., None].expand(-1, -1, self.dh), x, "amax")      # each sentence, complete
        off = 10.0 * tid[..., None].float()
        sofar = (x + off).cummax(1).values - off                                  # the sentence heard last, up to this moment (the cue)
        ask = self.rc_ep_q(h1.to(v.dtype)).float()
        if not self.match: ask = ask + self.rc_ep_cue(sofar.to(v.dtype)).float()
        per = ask @ stored.transpose(1, 2) / math.sqrt(self.dh)                    # (B, t, n)
        if self.match:          # what all sentences share is taken away (separation), then overlap of the sentence heard last with each stored one
            k_ = tid.clamp(min=0)
            before = F.pad(stored.cumsum(1), (0, 0, 1, 0)).gather(1, k_[..., None].expand(-1, -1, self.dh))      # sum of the complete EARLIER sentences
            mu = (before + sofar) / (k_ + 1)[..., None].float()
            per = per + self.rc_ep_gain.float() * F.cosine_similarity((sofar - mu)[:, :, None, :], stored[:, None, :, :] - mu[:, :, None, :], dim=-1, eps=1e-4)
        bias = per.gather(2, tid.clamp(min=0)[:, None, :].expand(-1, T, -1))        # (B, t, s)
        return torch.cat([bias.new_zeros(B, T, 1), bias], 2)

    def _rguide(self, q, k, allowed, bias=None):
        """looking aid: self.rguide = (stream, moment, moment in the past where the letter it is about to say was heard)"""
        ib, it, spot = self.rguide
        if len(ib) == 0: return q.new_zeros(()).float()
        sc = (q.float()[ib, it][:, None, :] * k.float()[ib]).sum(-1) / math.sqrt(self.dh)       # not einsum: its backward needs a GPU kernel compile (Python.h) the laptop cannot do
        if bias is not None: sc = sc + bias[ib, it]
        ok = allowed[ib, it]
        logp = sc.masked_fill(~ok, float("-inf")).log_softmax(-1)
        pos = torch.arange(ok.shape[1], device=ok.device).float() - 1.0                          # entry s + 1 is moment s
        near = -0.5 * ((pos[None, :] - spot[:, None]) / GUIDE_WIDTH) ** 2
        near = torch.cat([near.new_full((len(ib), 1), -30.0), near[:, 1:]], 1)
        row = -torch.logsumexp((logp + near).masked_fill(~ok, float("-inf")), -1)
        use = ok[:, 1:].any(-1).float()
        return (row * use).sum() / use.sum().clamp(min=1.0)

    def _recall_step(self, v, clock, sound, spoke, cur, h1, st, kw=None, vw=None):
        """one moment.  The store keeps only moments WITH sound, so a long silence does not push anything out."""
        B = spoke.shape[0]; K, V, T_, n = st["rk"], st["rv"], st["rt"], st["rn"]
        ps = self._pos(clock).float()
        i = sound.nonzero(as_tuple=True)[0]
        if len(i):
            j = n[i] % RSPAN
            K[i, j] = self.rc_k(v[i]) + self.rc_pk(ps[i]); V[i, j] = self.rc_v(v[i]) + self.rc_pv(ps[i]); T_[i, j] = spoke[i]
            if self.wide: st["wk_"][i, j] = kw[i].to(st["wk_"].dtype); st["wv_"][i, j] = vw[i].to(st["wv_"].dtype)
            n = n + sound.long()
        old = (T_ >= 0) & (T_ < cur[:, None])
        mask = torch.cat([~old.any(-1, keepdim=True), old], -1)[:, None, None]
        z = K.new_zeros(B, 1, self.dh)
        extra = {}
        if self.episode:
            RP, cp, ct = st["rp"], st["cp"], st["ct"]
            sm, sk = st["sm"], st["sk"]
            ep = torch.tanh(self.rc_ep_in(v)).float()
            done = sound & (spoke != ct) & (ct >= 0)                                    # a new sentence starts: the one before is complete
            sm = sm + cp * done[:, None]; sk = sk + done.long()
            cp = torch.where(sound[:, None], torch.where((spoke != ct)[:, None], ep, torch.maximum(cp, ep)), cp); ct = torch.where(sound, spoke, ct)
            RP = torch.where(((T_ == spoke[:, None]) & sound[:, None])[..., None], cp[:, None, :], RP)         # every stored moment of this sentence
            ask = self.rc_ep_q(h1) if self.match else self.rc_ep_q(h1) + self.rc_ep_cue(cp)
            per = (ask[:, None, :] * RP).sum(-1) / math.sqrt(self.dh)
            if self.match:
                mu = (sm + cp) / (sk + 1)[:, None].float()
                per = per + self.rc_ep_gain * F.cosine_similarity((cp - mu)[:, None, :], RP - mu[:, None, :], dim=-1, eps=1e-4)
            mask = torch.where(mask, F.pad(per, (1, 0))[:, None, None], per.new_full((), float("-inf")))
            extra = dict(rp=RP, cp=cp, ct=ct, sm=sm, sk=sk)
        if self.recency:
            RS, lt, ns = st["rs"], st["lt"], st["ns"]
            fresh_ = sound & (spoke != lt); ns = ns + fresh_.long(); lt = torch.where(sound, spoke, lt)
            if len(i): RS[i, (n[i] - 1) % RSPAN] = ns[i]
            age_ = (ns[:, None] - 1 - (RS - 1)).clamp(min=0).float()
            new_ = F.pad(-torch.log1p(age_) * self.rc_age(h1).float(), (1, 0))[:, None, None]
            mask = mask + new_ if mask.dtype != torch.bool else torch.where(mask, new_, new_.new_full((), float("-inf")))
            extra.update(rs=RS, lt=lt, ns=ns)
        got = F.scaled_dot_product_attention(self.rc_q(h1)[:, None, None], torch.cat([z, K], 1)[:, None], torch.cat([z, V], 1)[:, None], attn_mask=mask)[:, 0, 0]
        out = self.rc_out(got)
        if self.wide:
            WK, WV = st["wk_"], st["wv_"]; zw = WK.new_zeros(B, 1, WK.shape[-1])
            split = lambda x: x.view(B, x.shape[1], self.heads, self.dh).transpose(1, 2)
            gw = F.scaled_dot_product_attention(split(self.rw_q(h1)[:, None]), split(torch.cat([zw, WK], 1)), split(torch.cat([zw, WV], 1)), attn_mask=mask)
            out = out + self.rw_out(gw.transpose(1, 2).reshape(B, -1)); extra.update(wk_=WK, wv_=WV)
        if self.gated: out = out * torch.sigmoid(self.rc_gate(h1))
        return out, dict(rk=K, rv=V, rt=T_, rn=n, **extra)

    def zero_state(self, B, like):
        dev = like.device; n = self.heads * self.dh
        st = dict(v=torch.zeros(B, KC - 1, self.d, device=dev), k=torch.zeros(B, SPAN, n, device=dev), val=torch.zeros(B, SPAN, n, device=dev),
                    turn=torch.full((B, SPAN), -2, dtype=torch.long, device=dev), spoke=torch.zeros(B, dtype=torch.long, device=dev),
                    cur=torch.full((B,), -1, dtype=torch.long, device=dev), clocks=torch.zeros(B, SPAN, device=dev), ka=torch.zeros(B, SPAN, 2 * self.dh, device=dev), va=torch.zeros(B, SPAN, 2 * self.dh, device=dev), acc=torch.zeros(B, device=dev), quiet=torch.full((B,), HANG + 1, dtype=torch.long, device=dev), clock=torch.zeros(B, dtype=torch.long, device=dev), t=0, h=None)
        if self.wide: st.update(wk_=torch.zeros(B, RSPAN, n, device=dev), wv_=torch.zeros(B, RSPAN, n, device=dev))
        if self.recall: st.update(rk=torch.zeros(B, RSPAN, self.dh, device=dev), rv=torch.zeros(B, RSPAN, self.dh, device=dev), rt=torch.full((B, RSPAN), -2, dtype=torch.long, device=dev), rn=torch.zeros(B, dtype=torch.long, device=dev))
        if self.recency: st.update(rs=torch.zeros(B, RSPAN, dtype=torch.long, device=dev), lt=torch.full((B,), -2, dtype=torch.long, device=dev), ns=torch.zeros(B, dtype=torch.long, device=dev))
        if self.episode: st.update(rp=torch.zeros(B, RSPAN, self.dh, device=dev), cp=torch.full((B, self.dh), -1.0, device=dev), ct=torch.full((B,), -2, dtype=torch.long, device=dev), sm=torch.zeros(B, self.dh, device=dev), sk=torch.zeros(B, dtype=torch.long, device=dev))
        return st

    def step(self, mel, sil, fb, heard, p, h1, st):
        """one moment: mel (B,40), fb (B,), heard (B,H), p (B,256), h1 (B,h_dim) -> ((B,257), new state)"""
        B = fb.shape[0]
        if st is None: st = self.zero_state(B, heard)
        quiet = torch.where((mel - sil).float().mean(-1) > THR, torch.zeros_like(st["quiet"]), st["quiet"] + 1)      # moments since it was last loud
        sound = (quiet <= HANG) & (fb == NONE)
        spoke = st["spoke"] + (fb != NONE).long()
        fresh = sound & (spoke != st["cur"])
        cur = torch.where(sound, spoke, st["cur"])
        clock = torch.where(fresh, torch.zeros_like(spoke), st["clock"] + sound.long())
        v = self._entry(mel, sil, heard, p).float()
        win = torch.cat([st["v"], v[:, None]], 1)
        v = v + torch.tanh(self.mix(self.ctx(win.transpose(1, 2))[:, :, 0]))
        k = self.wk(v) + self.wp(self._pos(clock).float()); val = self.wv(v)
        i = st["t"] % SPAN
        K, V, turn = st["k"], st["val"], st["turn"]
        K[:, i] = k; V[:, i] = val; turn[:, i] = torch.where(sound, spoke, spoke.new_full((), -2))       # (written in place: the state is only ever passed forward)
        n = min(st["t"] + 1, SPAN)
        q = self.wq(h1.float())
        mask = turn[:, :n] == cur[:, None]
        mask = torch.cat([~mask.any(-1, keepdim=True), mask], -1)[:, None, None]
        z = K.new_zeros(B, 1, K.shape[-1])
        KA, VA = st["ka"], st["va"]
        if self.look2:
            ps = self._pos(clock).float(); KA[:, i] = self.find_k(v) + self.find_pk(ps); VA[:, i] = self.find_v(v) + self.find_pv(ps)
            za = KA.new_zeros(B, 1, 2 * self.dh)
            q = q + self._steer(h1.float()[:, None], torch.cat([za, KA[:, :n]], 1), torch.cat([za, VA[:, :n]], 1), mask)[:, 0]
        acc, clocks = st["acc"], st["clocks"]; clocks[:, i] = clock.float()
        if self.ptr:
            a = self.adv(h1.float())
            acc = torch.where(cur != st["cur"], torch.zeros_like(acc), acc + F.softplus(a[:, 1]) * (fb != NONE))
            mask = self._prior(mask, F.pad(clocks[:, :n], (1, 0)), (7.0 * F.softplus(a[:, 0]) + acc)[:, None])
        split = lambda x: x.view(B, x.shape[1], self.heads, self.dh).transpose(1, 2)
        got = F.scaled_dot_product_attention(split(q[:, None]), split(torch.cat([z, K[:, :n]], 1)), split(torch.cat([z, V[:, :n]], 1)), attn_mask=mask)
        x = torch.cat([torch.tanh(self.qp(h1.float())), got.transpose(1, 2).reshape(B, -1)], -1)
        if self.recall:
            more, kept = self._recall_step(v, clock, sound, spoke, cur, h1.float(), st, k, val); x = x + more
        g, h = self.post(x[:, None], st["h"])
        new = dict(v=win[:, 1:], k=K, val=V, turn=turn, ka=KA, va=VA, clocks=clocks, acc=acc, spoke=spoke, cur=cur, quiet=quiet, clock=clock, t=st["t"] + 1, h=h)
        if self.recall: new.update(kept)
        return self.out(g[:, 0]), new
