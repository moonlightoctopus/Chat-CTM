def sub(path, old, new):
    raw = open(path, "rb").read(); crlf = b"\r\n" in raw; s = raw.decode("utf-8").replace("\r\n", "\n"); assert s.count(old) == 1, (path, old, s.count(old))
    s = s.replace(old, new); open(path, "wb").write((s.replace("\n", "\r\n") if crlf else s).encode("utf-8"))
sub("pipes.py", "n_aux=0, n_kind=0, motor=0, hear_at", "n_aux=0, n_kind=0, motor=0, inner=0, hear_at")
sub("pipes.py", "        self.ops_g = nn.Linear(motor, n_opsg) if (n_opsg and motor) else None",
    "        self.inner = nn.Linear(257, 128, bias=False) if (inner and motor) else None   # INNER EAR: the speech area also hears the model's OWN guess of the letters it is listening to (the hearing head)\n"
    "        if self.inner is not None: nn.init.zeros_(self.inner.weight)                     # (zero at first: a warm-started brain behaves exactly as before)\n"
    "        self.ops_g = nn.Linear(motor, n_opsg) if (n_opsg and motor) else None")
sub("pipes.py", "        said = self.mouth(feats)\n        if self.motor_n: said = said + self._speech(feats, fb, None)[0]\n        outs = (said, self.hear_head(heard))",
    "        said = self.mouth(feats); hl = self.hear_head(heard)\n        if self.motor_n: said = said + self._speech(feats, fb, None, hl)[0]\n        outs = (said, hl)")
sub("pipes.py", "    def _speech(self, feats, fb, mh):                                            # (B, T, features), (B, T) own letters, memory -> (what to add to the mouth, memory)\n        inp = torch.cat([torch.tanh(self.motor_in(feats)), self.motor_fb(fb)], -1)",
    "    def _speech(self, feats, fb, mh, hl=None):                                   # (B, T, features), (B, T) own letters, memory, hearing-head letters -> (what to add to the mouth, memory)\n"
    "        u = self.motor_in(feats)\n"
    "        if self.inner is not None and hl is not None: u = u + self.inner(hl.detach().float().softmax(-1)).to(u.dtype)\n"
    "        inp = torch.cat([torch.tanh(u), self.motor_fb(fb)], -1)")
sub("pipes.py", "        hs, t = state[0], state[2]; mh = state[3][0] if len(state) > 3 else None; x = self._input(mel_t, fb); new = []\n        for li, lay in enumerate(self.layers):",
    "        hs, t = state[0], state[2]; mh = state[3][0] if len(state) > 3 else None; x = self._input(mel_t, fb); new = []; heard = None\n        for li, lay in enumerate(self.layers):")
sub("pipes.py", "                new.append((h, acc))\n        top = ", "                new.append((h, acc))\n            if li == self.hear_at and self.inner is not None: heard = torch.tanh(x[:, :, :, 0]).flatten(1)\n        top = ")
sub("pipes.py", "        if self.motor_n: sp, mh = self._speech(top.flatten(1)[:, None], fb[:, None], mh); sp = sp[:, 0]",
    "        if self.motor_n: sp, mh = self._speech(top.flatten(1)[:, None], fb[:, None], mh, None if heard is None else self.hear_head(heard)[:, None]); sp = sp[:, 0]")
sub("stream.py", "motor=cfg.get(\"motor\", 0), hear_at=cfg.get(\"pipe_hear_at\")", "motor=cfg.get(\"motor\", 0), inner=cfg.get(\"pipe_inner\", 0), hear_at=cfg.get(\"pipe_hear_at\")")
sub("stream.py", "cfg = dict(core=\"pipe\", motor=a.motor, pipe_hear_at=", "cfg = dict(core=\"pipe\", motor=a.motor, pipe_inner=int(a.inner), pipe_hear_at=")
sub("stream.py", "ap.add_argument(\"--motor\", type=int, default=0, help=\"pipes: size of a recurrent SPEECH AREA between the brain and the mouth (0 = none)\");",
    "ap.add_argument(\"--motor\", type=int, default=0, help=\"pipes: size of a recurrent SPEECH AREA between the brain and the mouth (0 = none)\"); ap.add_argument(\"--inner\", action=\"store_true\", help=\"INNER EAR: the speech area also reads the hearing head's own letter guesses\");")
print("ok")
