import sys
p = sys.argv[1]; s = open(p, encoding='utf8').read()
assert 'speak_rt_frozen' not in s
old = "                        hl_ = m(M2_, torch.full_like(FB, NONE))[1].float()\n"
new = """                        fl_ = [(q_, q_.requires_grad) for q_ in m.parameters()] if a.speak_rt_frozen else []
                        for q_, _ in fl_: q_.requires_grad_(False)                    # the error reaches ONLY the talking head (through the ear and the core), no weights of the ear/core move from this loss
                        hl_ = m(M2_, torch.full_like(FB, NONE))[1].float()
                        for q_, r_ in fl_: q_.requires_grad_(r_)
"""
assert s.count(old) == 1; s = s.replace(old, new)
c = 'ap.add_argument("--speak_detach"'; assert s.count(c) == 1
s = s.replace(c, 'ap.add_argument("--speak_rt_frozen", type=int, default=0, help="1: the round-trip loss trains only the talking head (ear/core weights frozen for that pass)")\n        ' + c)
open(p, 'w', encoding='utf8').write(s); print('rt2 patched')
