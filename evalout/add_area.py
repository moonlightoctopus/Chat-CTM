import sys
sys.path.insert(0, ".")
exec(open("evalout/add_listen.py", encoding="utf8").read().split('patch("pipes.py"')[0])    # the CRLF-safe patch() helper only

patch("pipes.py", [
    ("motor=0, inner=0, listen=0, hear_at=None,", "motor=0, inner=0, listen=0, area=0, hear_at=None,"),
    ("        self.eye = nn.Linear(eye_dim, C * G * G) if eye_dim else None",
     "        self.hear_area = None\n        if area:                                                                     # HEARING AREA: a recurrent helper for the hearing head (hear_area.py)\n            import hear_area; self.hear_area = hear_area.HearArea(C * G * G, n_mel)\n        self.eye = nn.Linear(eye_dim, C * G * G) if eye_dim else None"),
    ("        said = self.mouth(feats); hl = self.hear_head(heard)\n",
     "        said = self.mouth(feats); hl = self.hear_head(heard)\n        if self.hear_area is not None: hl = hl + self.hear_area(heard, mel[..., :40], self.silence).to(hl.dtype)\n"),
    ("            hl = None if heard is None else self.hear_head(heard)\n",
     "            hl = None if heard is None else self.hear_head(heard)\n            if self.hear_area is not None and heard is not None:\n                more, ha = self.hear_area.step(heard, mel_t[..., :40], self.silence, ha); hl = hl + more.to(hl.dtype)\n"),
    ("        ls = state[3][2] if len(state) > 3 and len(state[3]) > 2 else None\n",
     "        ls = state[3][2] if len(state) > 3 and len(state[3]) > 2 else None\n        ha = state[3][3] if len(state) > 3 and len(state[3]) > 3 else None\n"),
    ("        return (new, top, t + 1, (mh, sp, ls)), None\n", "        return (new, top, t + 1, (mh, sp, ls, ha)), None\n"),
])
patch("stream.py", [
    ('listen=cfg.get("pipe_listen", 0), hear_at', 'listen=cfg.get("pipe_listen", 0), area=cfg.get("pipe_area", 0), hear_at'),
    ('pipe_listen=(2 if a.look2 else int(a.listen)), ', 'pipe_listen=(2 if a.look2 else int(a.listen)), pipe_area=int(a.area), '),
    ('ap.add_argument("--look2", action="store_true",', 'ap.add_argument("--area", action="store_true", help="HEARING AREA: a recurrent helper for the hearing head (hear_area.py)"); ap.add_argument("--look2", action="store_true",'),
])
