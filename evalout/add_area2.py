exec(open("evalout/add_listen.py", encoding="utf8").read().split('patch("pipes.py"')[0])
patch("pipes.py", [("if li == self.hear_at and (self.inner is not None or self.listen is not None): heard", "if li == self.hear_at and (self.inner is not None or self.listen is not None or self.hear_area is not None): heard")])
patch("stream.py", [
    ('    if getattr(m, "listen", None) is not None:                              # the listening memory starts from nothing: it learns 5x faster than the rest\n        pg_ = [dict(params=[p_ for n_, p_ in m.named_parameters() if not n_.startswith("listen.")]), dict(params=list(m.listen.parameters()), mult=5.0)]\n',
     '    fast_ = [n_ for n_ in ("listen", "hear_area") if getattr(m, n_, None) is not None]\n    if fast_:                                                               # the added parts start from little or nothing: they learn 5x faster than the rest\n        pg_ = [dict(params=[p_ for n_, p_ in m.named_parameters() if n_.split(".")[0] not in fast_]), dict(params=[p_ for n_, p_ in m.named_parameters() if n_.split(".")[0] in fast_], mult=5.0)]\n'),
])
