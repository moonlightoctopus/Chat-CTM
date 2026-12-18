"""One-time patch (2026-12-13): BUILT-IN sentence matching (episode_mini.py arm 'match'); cfg pipe_episode = 2.  1 (learned matching) stays."""
exec(open("evalout/add_episode.py", encoding="utf8").read().split("L = []")[0])
patch("listen_mem.py", [
    ("        self.episode = bool(episode) and bool(recall)\n", "        self.episode = bool(episode) and bool(recall); self.match = self.episode and int(episode) == 2\n"),
    ("            self.rc_ep_q = nn.Linear(h_dim, dh); self.rc_ep_cue = nn.Linear(dh, dh, bias=False)       # asked for by the speech area AND by the sentence heard last\n"
     "            for p_ in (self.rc_ep_q.weight, self.rc_ep_q.bias, self.rc_ep_cue.weight): nn.init.zeros_(p_)     # no effect at first\n",
     "            self.rc_ep_q = nn.Linear(h_dim, dh)                              # asked for by the speech area AND by the sentence heard last\n"
     "            for p_ in (self.rc_ep_q.weight, self.rc_ep_q.bias): nn.init.zeros_(p_)\n"
     "            if self.match: self.rc_ep_gain = nn.Parameter(torch.tensor(3.0))  # BUILT-IN matching (CA3 overlap): only its strength is learned\n"
     "            else: self.rc_ep_cue = nn.Linear(dh, dh, bias=False); nn.init.zeros_(self.rc_ep_cue.weight)         # learned matching: no effect at first\n"),
    ("        ask = self.rc_ep_q(h1.to(v.dtype)).float() + self.rc_ep_cue(sofar.to(v.dtype)).float()\n        per = ask @ stored.transpose(1, 2) / math.sqrt(self.dh)                    # (B, t, n)\n",
     "        ask = self.rc_ep_q(h1.to(v.dtype)).float()\n"
     "        if not self.match: ask = ask + self.rc_ep_cue(sofar.to(v.dtype)).float()\n"
     "        per = ask @ stored.transpose(1, 2) / math.sqrt(self.dh)                    # (B, t, n)\n"
     "        if self.match:          # what all sentences share is taken away (separation), then overlap of the sentence heard last with each stored one\n"
     "            k_ = tid.clamp(min=0)\n"
     "            before = F.pad(stored.cumsum(1), (0, 0, 1, 0)).gather(1, k_[..., None].expand(-1, -1, self.dh))      # sum of the complete EARLIER sentences\n"
     "            mu = (before + sofar) / (k_ + 1)[..., None].float()\n"
     "            per = per + self.rc_ep_gain.float() * F.cosine_similarity((sofar - mu)[:, :, None, :], stored[:, None, :, :] - mu[:, :, None, :], dim=-1)\n"),
    ("            RP, cp, ct = st[\"rp\"], st[\"cp\"], st[\"ct\"]\n            ep = torch.tanh(self.rc_ep_in(v)).float()\n",
     "            RP, cp, ct = st[\"rp\"], st[\"cp\"], st[\"ct\"]\n            sm, sk = st[\"sm\"], st[\"sk\"]\n            ep = torch.tanh(self.rc_ep_in(v)).float()\n"
     "            done = sound & (spoke != ct) & (ct >= 0)                                    # a new sentence starts: the one before is complete\n"
     "            sm = sm + cp * done[:, None]; sk = sk + done.long()\n"),
    ("            per = ((self.rc_ep_q(h1) + self.rc_ep_cue(cp))[:, None, :] * RP).sum(-1) / math.sqrt(self.dh)\n",
     "            ask = self.rc_ep_q(h1) if self.match else self.rc_ep_q(h1) + self.rc_ep_cue(cp)\n"
     "            per = (ask[:, None, :] * RP).sum(-1) / math.sqrt(self.dh)\n"
     "            if self.match:\n"
     "                mu = (sm + cp) / (sk + 1)[:, None].float()\n"
     "                per = per + self.rc_ep_gain * F.cosine_similarity((cp - mu)[:, None, :], RP - mu[:, None, :], dim=-1)\n"),
    ("            extra = dict(rp=RP, cp=cp, ct=ct)\n", "            extra = dict(rp=RP, cp=cp, ct=ct, sm=sm, sk=sk)\n"),
    ("ct=torch.full((B,), -2, dtype=torch.long, device=dev))\n", "ct=torch.full((B,), -2, dtype=torch.long, device=dev), sm=torch.zeros(B, self.dh, device=dev), sk=torch.zeros(B, dtype=torch.long, device=dev))\n"),
])
patch("pipes.py", [])
patch("stream.py", [
    ("pipe_episode=int(a.recall_mem and a.recall_episode), ", "pipe_episode=int(a.recall_mem) * (2 if a.recall_match else int(a.recall_episode)), "),
    ("    new_ep_ = a.recall_mem and a.recall_episode and", "    new_ep_ = a.recall_mem and (a.recall_episode or a.recall_match) and"),
    ("ap.add_argument(\"--recall_episode\", action=\"store_true\"",
     "ap.add_argument(\"--recall_match\", action=\"store_true\", help=\"with --recall_mem: SENTENCE CUE with built-in matching - the sentence just heard calls up the stored sentence that overlaps it\"); ap.add_argument(\"--recall_episode\", action=\"store_true\""),
])
print("patched")
