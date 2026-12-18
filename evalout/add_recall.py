exec(open("evalout/add_listen.py", encoding="utf8").read().split('patch("pipes.py"')[0])

METHODS = '''    # ---- HIPPOCAMPUS (BRAIN.md, --recall_mem): what was heard in EARLIER turns stays findable.  The memory above is wiped whenever it speaks; this one is not. ----
    def _recall(self, v, clock, sound, spoke, cur, h1, causal):
        """whole time line: v (B,T,d) entries, h1 (B,T,h) speech-area state -> (B,T,post input) to add"""
        B, T = spoke.shape
        ps = self._pos(clock).to(v.dtype)
        k = self.rc_k(v) + self.rc_pk(ps); val = self.rc_v(v) + self.rc_pv(ps)
        old = causal[None] & sound[:, None, :] & (spoke[:, None, :] < cur[:, :, None])             # (B, t, s): sound of a turn before the one it is in
        mask = torch.cat([~old.any(-1, keepdim=True), old], -1)[:, None]
        z = k.new_zeros(B, 1, self.dh); k = torch.cat([z, k], 1); val = torch.cat([z, val], 1)
        q = self.rc_q(h1.to(v.dtype))
        got = F.scaled_dot_product_attention(q[:, None], k[:, None].to(q.dtype), val[:, None].to(q.dtype), attn_mask=mask)[:, 0]
        self.rguide_loss = None
        if getattr(self, "rguide", None) is not None: self.rguide_loss = self._rguide(q, k, mask[:, 0])
        return self.rc_out(got.to(v.dtype))

    def _rguide(self, q, k, allowed):
        """looking aid: self.rguide = (stream, moment, moment in the past where the letter it is about to say was heard)"""
        ib, it, spot = self.rguide
        if len(ib) == 0: return q.new_zeros(()).float()
        sc = torch.einsum("nd,nsd->ns", q.float()[ib, it], k.float()[ib]) / math.sqrt(self.dh)
        ok = allowed[ib, it]
        logp = sc.masked_fill(~ok, float("-inf")).log_softmax(-1)
        pos = torch.arange(ok.shape[1], device=ok.device).float() - 1.0                          # entry s + 1 is moment s
        near = -0.5 * ((pos[None, :] - spot[:, None]) / GUIDE_WIDTH) ** 2
        near = torch.cat([near.new_full((len(ib), 1), -30.0), near[:, 1:]], 1)
        row = -torch.logsumexp((logp + near).masked_fill(~ok, float("-inf")), -1)
        use = ok[:, 1:].any(-1).float()
        return (row * use).sum() / use.sum().clamp(min=1.0)

    def _recall_step(self, v, clock, sound, spoke, cur, h1, st):
        """one moment.  The store keeps only moments WITH sound, so a long silence does not push anything out."""
        B = spoke.shape[0]; K, V, T_, n = st["rk"], st["rv"], st["rt"], st["rn"]
        ps = self._pos(clock).float()
        i = sound.nonzero(as_tuple=True)[0]
        if len(i):
            j = n[i] % RSPAN
            K[i, j] = self.rc_k(v[i]) + self.rc_pk(ps[i]); V[i, j] = self.rc_v(v[i]) + self.rc_pv(ps[i]); T_[i, j] = spoke[i]
            n = n + sound.long()
        old = (T_ >= 0) & (T_ < cur[:, None])
        mask = torch.cat([~old.any(-1, keepdim=True), old], -1)[:, None, None]
        z = K.new_zeros(B, 1, self.dh)
        got = F.scaled_dot_product_attention(self.rc_q(h1)[:, None, None], torch.cat([z, K], 1)[:, None], torch.cat([z, V], 1)[:, None], attn_mask=mask)[:, 0, 0]
        return self.rc_out(got), dict(rk=K, rv=V, rt=T_, rn=n)

'''

patch("listen_mem.py", [
('SPAN = 512            # live: how many past moments the store holds\n', 'SPAN = 512            # live: how many past moments the store holds\nRSPAN = 512           # live, recall store: how many moments WITH SOUND it keeps (about 10 s of speech)\n'),
('post=256, ptr=0, look2=False):\n', 'post=256, ptr=0, look2=False, recall=False):\n'),
('        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)\n',
 '        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)\n        self.recall = recall\n        if recall:\n            self.rc_q = nn.Linear(h_dim, dh); self.rc_k = nn.Linear(d, dh); self.rc_v = nn.Linear(d, dh)\n            self.rc_pk = nn.Linear(2 * NPOS, dh, bias=False); self.rc_pv = nn.Linear(2 * NPOS, dh, bias=False)\n            self.rc_out = nn.Linear(dh, 128 + heads * dh)\n            nn.init.zeros_(self.rc_out.weight); nn.init.zeros_(self.rc_out.bias)    # no effect at first: a warm-started brain behaves exactly as before\n'),
('        x = torch.cat([torch.tanh(self.qp(h1.to(v.dtype))), got.to(v.dtype)], -1)\n',
 '        x = torch.cat([torch.tanh(self.qp(h1.to(v.dtype))), got.to(v.dtype)], -1)\n        if self.recall: x = x + self._recall(v, clock, sound, spoke, cur, h1, causal).to(x.dtype)\n'),
('    def zero_state(self, B, like):\n', METHODS + '    def zero_state(self, B, like):\n'),
('        return dict(v=torch.zeros(B, KC - 1, self.d, device=dev),', '        st = dict(v=torch.zeros(B, KC - 1, self.d, device=dev),'),
('t=0, h=None)\n', 't=0, h=None)\n        if self.recall: st.update(rk=torch.zeros(B, RSPAN, self.dh, device=dev), rv=torch.zeros(B, RSPAN, self.dh, device=dev), rt=torch.full((B, RSPAN), -2, dtype=torch.long, device=dev), rn=torch.zeros(B, dtype=torch.long, device=dev))\n        return st\n'),
('        x = torch.cat([torch.tanh(self.qp(h1.float())), got.transpose(1, 2).reshape(B, -1)], -1)\n',
 '        x = torch.cat([torch.tanh(self.qp(h1.float())), got.transpose(1, 2).reshape(B, -1)], -1)\n        if self.recall:\n            more, kept = self._recall_step(v, clock, sound, spoke, cur, h1.float(), st); x = x + more\n'),
('t=st["t"] + 1, h=h)\n', 't=st["t"] + 1, h=h)\n        if self.recall: new.update(kept)\n')])

patch("pipes.py", [
('area=0, predict=0, hear_at=None,', 'area=0, predict=0, recall=0, hear_at=None,'),
('look2=(listen >= 2))\n', 'look2=(listen >= 2), recall=bool(recall))\n')])

ROWS = '''def _recall_rows(wins, T):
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
'''

patch("stream.py", [
('def _gpu_stats():\n', ROWS),
('CORRUPT_P = 0.0; CHAIN_POOL = {}', 'RECALL = None; _RFILL = {"the", "you", "your", "has", "have", "like", "name", "what", "who", "color", "okay"}   # --recall: two-turn practice\nCORRUPT_P = 0.0; CHAIN_POOL = {}'),
('    for _ in range(k):\n        img = None\n        if ey and rng.random() < ey["p"]:',
 '    forced = []\n    if splice and RECALL is not None and rng.random() < RECALL["p"]:       # told something ... (sometimes other talk) ... asked about it\n        told_, asked_ = rng.choice(RECALL["pairs"])\n        forced = [told_] + ([rng.choice(items)] if rng.random() < 0.3 else []) + [asked_]\n        k = max(k, len(forced))\n    for _ in range(k):\n        img = None\n        if forced: mel, reply, say = forced.pop(0)\n        elif ey and rng.random() < ey["p"]:'),
('def fitness_eval(m, items, sil, dev, reps=2):', 'def fitness_eval(m, items, sil, dev, reps=2, group=3, skip=()):'),
('        for i in range(0, len(items), 3):\n            grp = items[i:i + 3];', '        for i in range(0, len(items), group):\n            grp = items[i:i + group];'),
('        for (p0, pend, rend, reply, say) in ss[b][3]:\n            got = "".join(', '        for (p0, pend, rend, reply, say) in ss[b][3]:\n            if reply in skip: continue\n            got = "".join('),
('    global LATENCY, S, STRIDE, GAP_SCALE, RECIPE, TCAP\n', '    global LATENCY, S, STRIDE, GAP_SCALE, RECIPE, TCAP, RECALL\n'),
('    if a.data2:                                                             # an extra practice set',
 '    RECALL = None\n    if a.recall:\n        rc_ = load_items_norm(a.recall, ["v0"], a.stride, st)\n        RECALL = dict(pairs=[(rc_[i_], rc_[i_ + 1]) for i_ in range(0, len(rc_) - 1, 2)], p=a.recall_p)\n        RECALL["asked"] = {q_[2] for _, q_ in RECALL["pairs"]}\n        print(f"MEMORY practice: {len(RECALL[\'pairs\'])} two-turn conversations, in {a.recall_p:.0%} of streams; recall memory {\'ON\' if a.recall_mem else \'off\'}", flush=True)\n    if a.data2:                                                             # an extra practice set'),
('    if fast_:                                                               # the added parts start from little or nothing: they learn 5x faster than the rest\n        pg_ = [dict(params=[p_ for n_, p_ in m.named_parameters() if n_.split(".")[0] not in fast_]), dict(params=[p_ for n_, p_ in m.named_parameters() if n_.split(".")[0] in fast_], mult=5.0)]\n',
 '    new_rc_ = a.recall_mem and not (a.init and any(k_.startswith("listen.rc_") for k_ in keep))      # the recall memory is new in this run\n    isfast_ = lambda n_: n_.split(".")[0] in fast_ or (new_rc_ and n_.startswith("listen.rc_"))\n    if fast_ or new_rc_:                                                    # the added parts start from little or nothing: they learn 5x faster than the rest\n        pg_ = [dict(params=[p_ for n_, p_ in m.named_parameters() if not isfast_(n_)]), dict(params=[p_ for n_, p_ in m.named_parameters() if isfast_(n_)], mult=5.0)]\n'),
('            listen_.guide = tuple(x_.to(dev) for x_ in look_)\n',
 '            listen_.guide = tuple(x_.to(dev) for x_ in look_)\n            if RECALL is not None and getattr(listen_, "recall", False): listen_.rguide = tuple(x_.to(dev) for x_ in _recall_rows(wins, TG.shape[1]))\n'),
('        if listen_ is not None: look_loss = listen_.guide_loss; listen_.guide = None\n',
 '        if listen_ is not None: look_loss = listen_.guide_loss; listen_.guide = None\n        rlook_loss = torch.zeros((), device=dev)\n        if listen_ is not None and getattr(listen_, "rguide", None) is not None: rlook_loss = listen_.rguide_loss; listen_.rguide = None\n'),
('+ 0.3 * look_loss;', '+ 0.3 * look_loss + 0.3 * rlook_loss;'),
('(f" look {look_loss.item():.3f}" if a.listen else "")', '(f" look {look_loss.item():.3f}" if a.listen else "") + (f" recall-look {rlook_loss.item():.3f}" if a.recall_mem else "")'),
('        if PICK is not None:\n            for task_ in ("last", "number"):',
 '        if a.recall_test:\n            its_ = load_items_norm(a.recall_test, ["v0"], a.stride, st); ex2_, sim2_ = fitness_eval(m, its_, sil.to(dev), dev, reps=1, group=2, skip=("okay",))\n            print(f"RECALL (asked about something said in an EARLIER turn): exact {ex2_:.4f} match {sim2_:.4f}  (n={len(its_) // 2})", flush=True)\n        if PICK is not None:\n            for task_ in ("last", "number"):'),
('pipe_predict=int(a.predict_w > 0), ', 'pipe_predict=int(a.predict_w > 0), pipe_recall=int(a.recall_mem), '),
('predict=cfg.get("pipe_predict", 0), ', 'predict=cfg.get("pipe_predict", 0), recall=cfg.get("pipe_recall", 0), '),
('ap.add_argument("--predict_w", type=float,', 'ap.add_argument("--recall", default=None, help="data_recall.pt: two-turn practice (told something, asked later)"); ap.add_argument("--recall_p", type=float, default=0.15, help="share of training streams that hold such a conversation"); ap.add_argument("--recall_mem", action="store_true", help="RECALL MEMORY: the speech area can also look back at EARLIER turns (needs --listen/--look2)"); ap.add_argument("--recall_test", default=None, help="data_recall_test.pt: scored at the end"); ap.add_argument("--predict_w", type=float,')])
