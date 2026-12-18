exec(open("evalout/add_listen.py", encoding="utf8").read().split('patch("pipes.py"')[0])

patch("hear_area.py", [
('KS = 5                                                                           # moments of sound seen at once (now and the 4 before: causal)\n',
 'KS = 5                                                                           # moments of sound seen at once (now and the 4 before: causal)\nAHEAD = (3, 8)                                                                   # next-sound practice: how many moments ahead it guesses (60 and 160 ms)\n'),
('    def __init__(self, heard_dim, n_mel=40, d=128, h=384, layers=2):\n        super().__init__()\n',
 '    def __init__(self, heard_dim, n_mel=40, d=128, h=384, layers=2, predict=False):\n        super().__init__()\n'),
('        self.out = nn.Linear(h, 257); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)\n',
 '        self.out = nn.Linear(h, 257); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)\n        self.pred = nn.Linear(h, len(AHEAD) * n_mel) if predict else None          # NEXT-SOUND practice (BRAIN.md): guess the sound it is about to hear, as the auditory cortex does.  No labels needed.\n        self.pred_loss = None\n'),
('            if g is None: g = self.gru(u)[0]\n            return self.out(g)\n',
 '            if g is None: g = self.gru(u)[0]\n            if self.pred is not None and torch.is_grad_enabled(): self.pred_loss = self.next_sound_loss(g, mel - sil)\n            return self.out(g)\n\n    def next_sound_loss(self, g, s):                                             # g (B, T, h) state, s (B, T, n_mel) sound above silence\n        """how wrong the guesses of the coming sound were, counted only where there IS sound coming (guessing silence is no practice)"""\n        loud = (s.mean(-1) > 0.4).float()\n        p = self.pred(g).view(g.shape[0], g.shape[1], len(AHEAD), -1)\n        tot = g.new_zeros(()); n = g.new_zeros(())\n        for i, k in enumerate(AHEAD):\n            d = F.smooth_l1_loss(p[:, :-k, i], s[:, k:], reduction="none").mean(-1)\n            tot = tot + (d * loud[:, k:]).sum(); n = n + loud[:, k:].sum()\n        return tot / n.clamp(min=1.0)\n')])

patch("pipes.py", [
('listen=0, area=0, hear_at=None,', 'listen=0, area=0, predict=0, hear_at=None,'),
('            import hear_area; self.hear_area = hear_area.HearArea(C * G * G, n_mel)\n',
 '            import hear_area; self.hear_area = hear_area.HearArea(C * G * G, n_mel, predict=bool(predict))\n')])

patch("stream.py", [
('area=cfg.get("pipe_area", 0), hear_at=', 'area=cfg.get("pipe_area", 0), predict=cfg.get("pipe_predict", 0), hear_at='),
('pipe_area=int(a.area), pipe_hear_at=', 'pipe_area=int(a.area), pipe_predict=int(a.predict_w > 0), pipe_hear_at='),
('        loss = ce + a.ctc_w * ctc + a.aux_w * aux_loss',
 '        pred_loss = m.hear_area.pred_loss if (a.predict_w > 0 and getattr(m, "hear_area", None) is not None) else torch.zeros((), device=dev)\n        loss = a.predict_w * pred_loss + ce + a.ctc_w * ctc + a.aux_w * aux_loss'),
('(f" look {look_loss.item():.3f}" if a.listen else "")', '(f" look {look_loss.item():.3f}" if a.listen else "") + (f" next-sound {pred_loss.item():.3f}" if a.predict_w > 0 else "")'),
('ap.add_argument("--look2", action="store_true",', 'ap.add_argument("--predict_w", type=float, default=0.0, help="NEXT-SOUND practice: weight of the hearing area guessing the sound 60 and 160 ms ahead (needs --area); 0 = off"); ap.add_argument("--look2", action="store_true",')])
