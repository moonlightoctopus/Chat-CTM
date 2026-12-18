p = "listen_mem.py"; s = open(p, encoding="utf8").read()
def sub(a, b):
    global s
    assert s.count(a) == 1, a; s = s.replace(a, b)
sub("heads=4, dh=64, post=256):\n        super().__init__()\n        self.heads, self.dh, self.d = heads, dh, d\n",
    """heads=4, dh=64, post=256, ptr=0):
        super().__init__()
        self.heads, self.dh, self.d, self.ptr = heads, dh, d, ptr
        if ptr:     # POINTER heads: also drawn to a spot that starts somewhere in the heard sound and moves forward as it speaks (learned start, speed and width)
            self.adv = nn.Linear(h_dim, 2); nn.init.zeros_(self.adv.weight)
            with torch.no_grad(): self.adv.bias.copy_(torch.tensor([2.0, 1.5]))        # start: about 14 sound-moments in; speed: about 1.7 per speaking moment
            self.width = nn.Parameter(torch.full((ptr,), math.log(5.0)))
""")
# ---- training path
sub("        mask = F.pad(mask, (1, 0), value=True)[:, None]                     # one empty entry that can always be looked at\n",
    """        mask = F.pad(mask, (1, 0), value=True)[:, None]                     # one empty entry that can always be looked at
        if self.ptr:
            a = self.adv(h1.float())
            start = 7.0 * F.softplus(a[..., 0]); acc = (F.softplus(a[..., 1]) * (fb != NONE)).cumsum(1)
            fresh = cur != prev
            acc0 = torch.where(fresh, acc, acc.new_zeros(())).cummax(1).values       # (acc only grows, so cummax = the value at the latest turn start)
            where = start + acc - acc0                                      # (B, t)
            mask = self._prior(mask, F.pad(clock.float(), (1, 0)), where)
""")
sub("    def _entry(self, mel, sil, heard, p):",
    """    def _prior(self, mask, clock, where):
        \"\"\"allowed (B,1,t,s) + clock of every entry (B,s; entry 0 = the empty one) + pointer (B,t) -> additive attention mask (B,heads,t,s)\"\"\"
        wid = self.width.exp().clamp(1.0, 60.0)
        near = -0.5 * ((clock[:, None, None, :] - where[:, None, :, None]) / wid[None, :, None, None]) ** 2
        near = torch.cat([near.new_full((*near.shape[:3], 1), -8.0), near[..., 1:]], -1)
        add = torch.cat([near, near.new_zeros(near.shape[0], self.heads - self.ptr, *near.shape[2:])], 1)
        return add.masked_fill(~mask, float("-inf"))

    def _entry(self, mel, sil, heard, p):""")
sub("        got = F.scaled_dot_product_attention(split(q), split(k.to(q.dtype)), split(val.to(q.dtype)), attn_mask=mask)\n",
    "        got = F.scaled_dot_product_attention(split(q), split(k.to(q.dtype)), split(val.to(q.dtype)), attn_mask=mask.to(q.dtype) if self.ptr else mask)\n")
# ---- live path
sub("cur=torch.full((B,), -1, dtype=torch.long, device=dev), quiet=", "cur=torch.full((B,), -1, dtype=torch.long, device=dev), clocks=torch.zeros(B, SPAN, device=dev), acc=torch.zeros(B, device=dev), quiet=")
sub("        z = K.new_zeros(B, 1, K.shape[-1])\n",
    """        z = K.new_zeros(B, 1, K.shape[-1])
        acc, clocks = st["acc"], st["clocks"]; clocks[:, i] = clock.float()
        if self.ptr:
            a = self.adv(h1.float())
            acc = torch.where(cur != st["cur"], torch.zeros_like(acc), acc + F.softplus(a[:, 1]) * (fb != NONE))
            mask = self._prior(mask, F.pad(clocks[:, :n], (1, 0)), (7.0 * F.softplus(a[:, 0]) + acc)[:, None])
""")
sub("new = dict(v=win[:, 1:], k=K, val=V, turn=turn,", "new = dict(v=win[:, 1:], k=K, val=V, turn=turn, clocks=clocks, acc=acc,")
open(p, "w", encoding="utf8", newline="").write(s)
