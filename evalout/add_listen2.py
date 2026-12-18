exec(open("evalout/add_listen.py").read().split('\npatch("pipes.py"')[0])
patch("stream.py", [
    ('    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4, fused=bool(a.fast_loss and dev == "cuda"))\n    w = torch.ones(257, device=dev)',
     '    pg_ = m.parameters()\n    if getattr(m, "listen", None) is not None:                              # the listening memory starts from nothing: it learns 5x faster than the rest\n        pg_ = [dict(params=[p_ for n_, p_ in m.named_parameters() if not n_.startswith("listen.")]), dict(params=list(m.listen.parameters()), mult=5.0)]\n    opt = torch.optim.AdamW(pg_, lr=a.lr, weight_decay=1e-4, fused=bool(a.fast_loss and dev == "cuda"))\n    w = torch.ones(257, device=dev)'),
    ('for g in opt.param_groups: g["lr"] = a.lr * min(1, it / 50) * dec', 'for g in opt.param_groups: g["lr"] = a.lr * min(1, it / 50) * dec * g.get("mult", 1.0)'),
])
