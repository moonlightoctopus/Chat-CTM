import sys
p=sys.argv[1]; s=open(p,encoding='utf8').read()
BLK='    if a.axis_taper > 0:                                                             # AXIS TAPER: the 20 off-axis taps of every depthwise pipe kernel fade to zero over this many steps (x0.001), then are cut: a gentle road to the six-neighbour core\n        off_ = torch.ones(1, 1, 3, 3, 3); off_[0, 0, 1, 1, 1] = 0\n        for d_ in (-1, 1): off_[0, 0, 1 + d_, 1, 1] = off_[0, 0, 1, 1 + d_, 1] = off_[0, 0, 1, 1, 1 + d_] = 0\n        tp_ = [0, 0.001 ** (1.0 / a.axis_taper)]\n        def taper_hook_(optimizer_, args_, kwargs_):\n            tp_[0] += 1\n            with torch.no_grad():\n                for n_, p_ in m.named_parameters():\n                    if n_.startswith("layers.") and n_.endswith("pipes.0.weight") and p_.dim() == 5:\n                        o_ = off_.to(device=p_.device, dtype=p_.dtype); p_.mul_(1 - o_ * (1 - (tp_[1] if tp_[0] < a.axis_taper else 0.0)))\n        opt.register_step_post_hook(taper_hook_); print(f"axis taper: off-axis pipe taps fade out over {a.axis_taper} steps", flush=True)\n'
anchor='    w = torch.ones(257, device=dev); w[QUIET] = a.quiet_w'
assert s.count(anchor)==1 and 'axis_taper' not in s
s=s.replace(anchor,BLK+anchor)
c='ap.add_argument("--axis_only"'; assert s.count(c)==1
s=s.replace(c,'ap.add_argument("--axis_taper", type=int, default=0, help="fade the off-axis pipe taps to zero over this many steps (then cut them)")\n        '+c)
open(p,'w',encoding='utf8').write(s); print('taper patched')
