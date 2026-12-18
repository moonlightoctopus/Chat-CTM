exec(open("evalout/add_listen.py").read().split('\npatch("pipes.py"')[0])
patch("listen_mem.py", [
    ("        mask = F.pad(mask, (1, 0), value=True)[:, None]                     # one empty entry that can always be looked at\n",
     "        mask = torch.cat([~mask.any(-1, keepdim=True), mask], -1)[:, None]   # the empty entry only while there is nothing to look at (with it always open it learned to look THERE and ignore the memory)\n"),
    ("        z = k.new_zeros(B, 1, k.shape[-1]); k = torch.cat([z, k], 1); val = torch.cat([z, val], 1)\n        split = lambda x: x.view(B, x.shape[1], self.heads, self.dh).transpose(1, 2)\n",
     "        z = k.new_zeros(B, 1, k.shape[-1]); k = torch.cat([z, k], 1); val = torch.cat([z, val], 1)\n        split = lambda x: x.view(B, x.shape[1], self.heads, self.dh).transpose(1, 2)\n        self.guide_loss = None\n        if getattr(self, \"guide\", None) is not None: self.guide_loss = self._guide(split(q)[:, 0], split(k)[:, 0], mask[:, 0], F.pad(clock.float(), (1, 0)))\n"),
    ("    def _entry(self, mel, sil, heard, p):",
     '''    def _guide(self, q, k, allowed, clock):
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

    def _entry(self, mel, sil, heard, p):'''),
    ("KC = 9 ", "GUIDE_WIDTH = 4.0     # the looking aid: how close (in sound moments) counts as the right spot\nKC = 9 "),
    ('        mask = F.pad(turn[:, :n] == cur[:, None], (1, 0), value=True)[:, None, None]\n',
     '        mask = turn[:, :n] == cur[:, None]\n        mask = torch.cat([~mask.any(-1, keepdim=True), mask], -1)[:, None, None]\n'),
])
patch("stream.py", [
    ('_CPU_PREV = (time.process_time(), time.time())\n',
     '''_CPU_PREV = (time.process_time(), time.time())


def _look_rows(wins, T):
    """LOOKING training aid (--listen): when the reply (or its first words) is part of what was said, note for each of its letters WHERE in the sound it was heard -> (stream, moment it must say it, fraction of the way through)"""
    rb, rt, fr = [], [], []
    for b, ws in enumerate(wins):
        for (p0, pend, rend, reply, say) in ws:
            words = reply.split(); hay = " " + say + " "; n = len(words)
            while n and " " + " ".join(words[:n]) + " " not in hay: n -= 1
            part = " ".join(words[:n])
            if len(part) < 3: continue
            j = hay.index(" " + part + " ")
            for i, c in enumerate(part):
                t = pend + LATENCY + i * S
                if c != " " and t < T: rb.append(b); rt.append(t); fr.append((j + i + 0.5) / max(1, len(say)))
    return (torch.tensor(rb, dtype=torch.long), torch.tensor(rt, dtype=torch.long), torch.tensor(fr, dtype=torch.float32))
'''),
    ("                    if (a.ops_w > 0 or a.opsg_w > 0) and OPS_MAP: pre_['ops'] = _ops_rows(b_[3], b_[2].shape[1], a)\n                    if dev == \"cuda\"",
     "                    if (a.ops_w > 0 or a.opsg_w > 0) and OPS_MAP: pre_['ops'] = _ops_rows(b_[3], b_[2].shape[1], a)\n                    if a.listen: pre_['look'] = _look_rows(b_[3], b_[2].shape[1])\n                    if dev == \"cuda\""),
    ("        tB = time.time()\n        with torch.autocast(",
     "        tB = time.time()\n        listen_ = getattr(m, \"listen\", None)\n        if listen_ is not None:\n            look_ = pre.pop(\"look\") if (pre is not None and \"look\" in pre) else _look_rows(wins, TG.shape[1])\n            listen_.guide = tuple(x_.to(dev) for x_ in look_)\n        with torch.autocast("),
    ("        ops_loss = torch.zeros((), device=dev); opsg_loss = torch.zeros((), device=dev)\n",
     "        ops_loss = torch.zeros((), device=dev); opsg_loss = torch.zeros((), device=dev); look_loss = torch.zeros((), device=dev)\n        if listen_ is not None: look_loss = listen_.guide_loss; listen_.guide = None\n"),
    ("+ a.opsg_w * opsg_loss; (torch.cuda.synchronize()", "+ a.opsg_w * opsg_loss + 0.3 * look_loss; (torch.cuda.synchronize()"),
    ('(f" opsg-ce {opsg_loss.item():.3f}" if a.opsg_w > 0 else "") + f" [', '(f" opsg-ce {opsg_loss.item():.3f}" if a.opsg_w > 0 else "") + (f" look {look_loss.item():.3f}" if a.listen else "") + f" ['),
])
