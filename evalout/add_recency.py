def patch(p, pairs):
    s = open(p, encoding="utf8", newline="").read(); nl = "\r\n" if "\r\n" in s else "\n"
    for a, b in pairs:
        a, b = a.replace("\n", nl), b.replace("\n", nl)
        assert s.count(a) == 1, (p, a, s.count(a)); s = s.replace(a, b)
    open(p, "w", encoding="utf8", newline="").write(s)

patch("listen_mem.py", [
 ("recall=False, episode=False):", "recall=False, episode=False, recency=False):"),
 ('        self.register_buffer("freq"', '        self.recency = bool(recency) and bool(recall)\n        if self.recency:    # NEWNESS (temporal context): how many sentences ago each stored moment was heard; the speech area says how much that matters now (nothing at first)\n            self.rc_age = nn.Linear(h_dim, 1)\n            for p_ in (self.rc_age.weight, self.rc_age.bias): nn.init.zeros_(p_)\n        self.register_buffer("freq"'),
 # whole time line
 ("            amask = torch.where(mask, bias[:, None].to(q.dtype), bias.new_full((), float(\"-inf\")).to(q.dtype))\n        got =",
  "        if self.recency:\n            prev_ = F.pad(cur[:, :-1], (1, 0), value=-1); tid_ = (sound & (spoke != prev_)).long().cumsum(1) - 1        # sentence number of the latest sound\n            age_ = (tid_[:, :, None] - tid_[:, None, :]).clamp(min=0).float()                                            # (B, t, s)\n            new_ = F.pad(-torch.log1p(age_) * self.rc_age(h1.to(v.dtype)).float(), (1, 0))\n            bias = new_ if bias is None else bias + new_\n        if bias is not None:\n            amask = torch.where(mask, bias[:, None].to(q.dtype), bias.new_full((), float(\"-inf\")).to(q.dtype))\n        got ="),
 # one moment
 ("            extra = dict(rp=RP, cp=cp, ct=ct, sm=sm, sk=sk)\n",
  "            extra = dict(rp=RP, cp=cp, ct=ct, sm=sm, sk=sk)\n        if self.recency:\n            RS, lt, ns = st[\"rs\"], st[\"lt\"], st[\"ns\"]\n            fresh_ = sound & (spoke != lt); ns = ns + fresh_.long(); lt = torch.where(sound, spoke, lt)\n            if len(i): RS[i, (n[i] - 1) % RSPAN] = ns[i]\n            age_ = (ns[:, None] - 1 - (RS - 1)).clamp(min=0).float()\n            new_ = F.pad(-torch.log1p(age_) * self.rc_age(h1).float(), (1, 0))[:, None, None]\n            mask = mask + new_ if mask.dtype != torch.bool else torch.where(mask, new_, new_.new_full((), float(\"-inf\")))\n            extra.update(rs=RS, lt=lt, ns=ns)\n"),
 ("        if self.episode: st.update(rp=", "        if self.recency: st.update(rs=torch.zeros(B, RSPAN, dtype=torch.long, device=dev), lt=torch.full((B,), -2, dtype=torch.long, device=dev), ns=torch.zeros(B, dtype=torch.long, device=dev))\n        if self.episode: st.update(rp="),
])
