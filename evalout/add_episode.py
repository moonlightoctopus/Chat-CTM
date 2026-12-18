"""One-time patch (2026-12-13): SENTENCE CUE for the recall memory (BRAIN.md check 18, episode_mini.py arm 'cue')."""
import sys


def patch(path, pairs):
    s = open(path, encoding="utf8", newline="").read(); crlf = "\r\n" in s; s = s.replace("\r\n", "\n")
    for a, b in pairs:
        assert s.count(a) == 1, (path, a[:80]); s = s.replace(a, b)
    open(path, "w", encoding="utf8", newline="").write(s.replace("\n", "\r\n") if crlf else s)


L = []
import re
src = open("listen_mem.py", encoding="utf8").read()
head = re.search(r"    def __init__\(self,.*?\):", src).group(0)
L.append((head, head[:-2] + ", episode=False):"))
L.append(("        self.register_buffer(\"freq\"",
          "        self.episode = bool(episode) and bool(recall)\n"
          "        if self.episode:    # SENTENCE CUE (hippocampal index + pattern completion): each stored moment also answers for what its WHOLE sentence contained;\n"
          "            self.rc_ep_in = nn.Linear(d, dh)                                  # the sentence pattern = strongest features over the sentence's sounds\n"
          "            self.rc_ep_q = nn.Linear(h_dim, dh); self.rc_ep_cue = nn.Linear(dh, dh, bias=False)       # asked for by the speech area AND by the sentence heard last\n"
          "            for p_ in (self.rc_ep_q.weight, self.rc_ep_q.bias, self.rc_ep_cue.weight): nn.init.zeros_(p_)     # no effect at first\n"
          "        self.register_buffer(\"freq\""))
L.append(("        q = self.rc_q(h1.to(v.dtype))\n        got = F.scaled_dot_product_attention(q[:, None], k[:, None].to(q.dtype), val[:, None].to(q.dtype), attn_mask=mask)[:, 0]\n        self.rguide_loss = None\n        if getattr(self, \"rguide\", None) is not None: self.rguide_loss = self._rguide(q, k, mask[:, 0])\n",
          "        q = self.rc_q(h1.to(v.dtype))\n"
          "        bias = None; amask = mask\n"
          "        if self.episode:\n"
          "            bias = self._sentence_bias(v, sound, spoke, cur, h1)                  # (B, t, 1 + s)\n"
          "            amask = torch.where(mask, bias[:, None].to(q.dtype), bias.new_full((), float(\"-inf\")).to(q.dtype))\n"
          "        got = F.scaled_dot_product_attention(q[:, None], k[:, None].to(q.dtype), val[:, None].to(q.dtype), attn_mask=amask)[:, 0]\n"
          "        self.rguide_loss = None\n"
          "        if getattr(self, \"rguide\", None) is not None: self.rguide_loss = self._rguide(q, k, mask[:, 0], bias)\n"))
L.append(("split(torch.cat([zw, vw], 1).to(qw.dtype)), attn_mask=mask)\n", "split(torch.cat([zw, vw], 1).to(qw.dtype)), attn_mask=amask)\n"))
L.append(("torch.cat([zw, kw], 1)[..., :self.dh].detach(), mask[:, 0])", "torch.cat([zw, kw], 1)[..., :self.dh].detach(), mask[:, 0], bias)"))
L.append(("    def _rguide(self, q, k, allowed):\n",
          "    def _sentence_bias(self, v, sound, spoke, cur, h1):\n"
          "        \"\"\"how well the sentence each past moment came from matches what is asked for now: (B, t, 1 + s), added to the attention scores (column 0 = empty entry)\"\"\"\n"
          "        B, T = spoke.shape\n"
          "        prev = F.pad(cur[:, :-1], (1, 0), value=-1)\n"
          "        tid = (sound & (spoke != prev)).long().cumsum(1) - 1                        # sentence number of the latest sound (-1: none yet)\n"
          "        ep = torch.tanh(self.rc_ep_in(v)).float()\n"
          "        x = torch.where(sound[..., None], ep, ep.new_full((), -1.0))\n"
          "        n = int(tid.max().item()) + 1 if T else 0; n = max(n, 1)\n"
          "        stored = x.new_full((B, n, self.dh), -1.0).scatter_reduce(1, tid.clamp(min=0)[..., None].expand(-1, -1, self.dh), x, \"amax\")      # each sentence, complete\n"
          "        off = 10.0 * tid[..., None].float()\n"
          "        sofar = (x + off).cummax(1).values - off                                  # the sentence heard last, up to this moment (the cue)\n"
          "        ask = self.rc_ep_q(h1.to(v.dtype)).float() + self.rc_ep_cue(sofar.to(v.dtype)).float()\n"
          "        per = ask @ stored.transpose(1, 2) / math.sqrt(self.dh)                    # (B, t, n)\n"
          "        bias = per.gather(2, tid.clamp(min=0)[:, None, :].expand(-1, T, -1))        # (B, t, s)\n"
          "        return torch.cat([bias.new_zeros(B, T, 1), bias], 2)\n\n"
          "    def _rguide(self, q, k, allowed, bias=None):\n"))
L.append(("        sc = (q.float()[ib, it][:, None, :] * k.float()[ib]).sum(-1) / math.sqrt(self.dh)       # not einsum: its backward needs a GPU kernel compile (Python.h) the laptop cannot do\n",
          "        sc = (q.float()[ib, it][:, None, :] * k.float()[ib]).sum(-1) / math.sqrt(self.dh)       # not einsum: its backward needs a GPU kernel compile (Python.h) the laptop cannot do\n"
          "        if bias is not None: sc = sc + bias[ib, it]\n"))
L.append(("        got = F.scaled_dot_product_attention(self.rc_q(h1)[:, None, None], torch.cat([z, K], 1)[:, None], torch.cat([z, V], 1)[:, None], attn_mask=mask)[:, 0, 0]\n",
          "        extra = {}\n"
          "        if self.episode:\n"
          "            RP, cp, ct = st[\"rp\"], st[\"cp\"], st[\"ct\"]\n"
          "            ep = torch.tanh(self.rc_ep_in(v)).float()\n"
          "            cp = torch.where(sound[:, None], torch.where((spoke != ct)[:, None], ep, torch.maximum(cp, ep)), cp); ct = torch.where(sound, spoke, ct)\n"
          "            RP = torch.where(((T_ == spoke[:, None]) & sound[:, None])[..., None], cp[:, None, :], RP)         # every stored moment of this sentence\n"
          "            per = ((self.rc_ep_q(h1) + self.rc_ep_cue(cp))[:, None, :] * RP).sum(-1) / math.sqrt(self.dh)\n"
          "            mask = torch.where(mask, F.pad(per, (1, 0))[:, None, None], per.new_full((), float(\"-inf\")))\n"
          "            extra = dict(rp=RP, cp=cp, ct=ct)\n"
          "        got = F.scaled_dot_product_attention(self.rc_q(h1)[:, None, None], torch.cat([z, K], 1)[:, None], torch.cat([z, V], 1)[:, None], attn_mask=mask)[:, 0, 0]\n"))
L.append(("        out = self.rc_out(got)\n        extra = {}\n        if self.wide:\n", "        out = self.rc_out(got)\n        if self.wide:\n"))
L.append(("out = out + self.rw_out(gw.transpose(1, 2).reshape(B, -1)); extra = dict(wk_=WK, wv_=WV)", "out = out + self.rw_out(gw.transpose(1, 2).reshape(B, -1)); extra.update(wk_=WK, wv_=WV)"))
L.append(("        return st\n\n    def step(", "        if self.episode: st.update(rp=torch.zeros(B, RSPAN, self.dh, device=dev), cp=torch.full((B, self.dh), -1.0, device=dev), ct=torch.full((B,), -2, dtype=torch.long, device=dev))\n        return st\n\n    def step("))
patch("listen_mem.py", L)

patch("pipes.py", [("recall=int(recall))", "recall=int(recall), episode=int(episode))"), ("recall=0, ", "recall=0, episode=0, ")])

patch("stream.py", [
    ("recall=cfg.get(\"pipe_recall\", 0), ", "recall=cfg.get(\"pipe_recall\", 0), episode=cfg.get(\"pipe_episode\", 0), "),
    ("pipe_area_h=a.area_h, ", "pipe_episode=int(a.recall_mem and a.recall_episode), pipe_area_h=a.area_h, "),
    ("    if new_gate_: print(\"retrieval gate is new in this run\", flush=True)\n",
     "    if new_gate_: print(\"retrieval gate is new in this run\", flush=True)\n"
     "    new_ep_ = a.recall_mem and a.recall_episode and not (a.init and any(k_.startswith(\"listen.rc_ep\") for k_ in keep))\n"
     "    if new_ep_: print(\"sentence cue is new in this run\", flush=True)\n"),
    ("(new_wide_ and n_.startswith(\"listen.rw_\"))\n", "(new_wide_ and n_.startswith(\"listen.rw_\")) or (new_ep_ and n_.startswith(\"listen.rc_ep\"))\n"),
    ("if fast_ or new_rc_ or new_gate_ or new_wide_:", "if fast_ or new_rc_ or new_gate_ or new_wide_ or new_ep_:"),
    ("ap.add_argument(\"--recall_wide\", action=\"store_true\"",
     "ap.add_argument(\"--recall_episode\", action=\"store_true\", help=\"with --recall_mem: SENTENCE CUE - recall also matches the whole sentence a sound came from against the sentence just heard\"); ap.add_argument(\"--recall_wide\", action=\"store_true\""),
])
print("patched")
