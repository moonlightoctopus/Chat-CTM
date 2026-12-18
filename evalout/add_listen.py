def patch(path, pairs):
    s = open(path, "rb").read().decode("utf8"); crlf = "\r\n" in s; s = s.replace("\r\n", "\n")
    for a, b in pairs:
        assert s.count(a) == 1, (path, a[:80], s.count(a)); s = s.replace(a, b)
    if crlf: s = s.replace("\n", "\r\n")
    open(path, "wb").write(s.encode("utf8")); print("patched", path, len(pairs))


patch("pipes.py", [
    ("motor=0, inner=0, hear_at=None,", "motor=0, inner=0, listen=0, hear_at=None,"),
    ('        self.ops_g = nn.Linear(motor, n_opsg) if (n_opsg and motor) else None',
     '        self.listen = None\n        if listen and motor:                                                         # LISTENING MEMORY: the speech area can look back at what it heard (listen_mem.py)\n            import listen_mem; self.listen = listen_mem.ListenMem(C * G * G, motor, n_mel)\n        self.ops_g = nn.Linear(motor, n_opsg) if (n_opsg and motor) else None'),
    ("        if self.motor_n: said = said + self._speech(feats, fb, None, hl)[0]\n",
     "        if self.motor_n:\n            add = self._speech(feats, fb, None, hl)[0]\n            if self.listen is not None: add = add + self.listen(mel[..., :40], self.silence, fb, heard, hl.detach().float().softmax(-1)[..., :256], self._g).to(add.dtype)\n            said = said + add\n"),
    ("        return self.motor_out(g.float()).to(feats.dtype), mh\n",
     "        if self.listen is not None: self._g = g                                      # the memory is asked from the speech area's state\n        return self.motor_out(g.float()).to(feats.dtype), mh\n"),
    ("if li == self.hear_at and self.inner is not None: heard = torch.tanh(x[:, :, :, 0]).flatten(1)",
     "if li == self.hear_at and (self.inner is not None or self.listen is not None): heard = torch.tanh(x[:, :, :, 0]).flatten(1)"),
    ("        if self.motor_n: sp, mh = self._speech(top.flatten(1)[:, None], fb[:, None], mh, None if heard is None else self.hear_head(heard)[:, None]); sp = sp[:, 0]\n        return (new, top, t + 1, (mh, sp)), None\n",
     "        ls = state[3][2] if len(state) > 3 and len(state[3]) > 2 else None\n        if self.motor_n:\n            hl = None if heard is None else self.hear_head(heard)\n            sp, mh = self._speech(top.flatten(1)[:, None], fb[:, None], mh, None if hl is None else hl[:, None]); sp = sp[:, 0]\n            if self.listen is not None:\n                add, ls = self.listen.step(mel_t[..., :40], self.silence, fb, heard.float(), hl.float().softmax(-1)[:, :256], self._g[:, 0], ls); sp = sp + add.to(sp.dtype)\n        return (new, top, t + 1, (mh, sp, ls)), None\n"),
])
patch("stream.py", [
    ('inner=cfg.get("pipe_inner", 0), hear_at', 'inner=cfg.get("pipe_inner", 0), listen=cfg.get("pipe_listen", 0), hear_at'),
    ('cfg = dict(core="pipe", motor=a.motor, pipe_inner=int(a.inner), ', 'cfg = dict(core="pipe", motor=a.motor, pipe_inner=int(a.inner), pipe_listen=int(a.listen), '),
    ('ap.add_argument("--inner", action="store_true", help="INNER EAR: the speech area also reads the hearing head\'s own letter guesses"); ',
     'ap.add_argument("--inner", action="store_true", help="INNER EAR: the speech area also reads the hearing head\'s own letter guesses"); ap.add_argument("--listen", action="store_true", help="LISTENING MEMORY: the speech area can look back at what it heard since it last spoke (listen_mem.py)"); '),
])
