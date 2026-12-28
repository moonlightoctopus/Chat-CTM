"""Apply the axis-only + pipe_noise edits to a stream.py (the clone's has other people's lines, so edit by string replacement, never copy).  python morning_patch.py <path to stream.py>"""
import sys
p = sys.argv[1]; s = open(p, encoding="utf8").read()
BLK = '    if a.prune > 0:                                                                  # SPARSE TRAINING (hardware: a zero weight is a skipped multiply): zero the P% smallest weights of every big tensor and keep them zero\n        for n_, p_ in m.named_parameters():\n            if p_.dim() < 2 or n_.endswith(".cell") or p_.numel() < 1000: continue\n            with torch.no_grad():\n                th_ = p_.abs().flatten().float().kthvalue(max(1, int(p_.numel() * a.prune / 100))).values; mk_ = (p_.abs() > th_).to(p_.dtype); p_.mul_(mk_)\n            p_.register_hook(lambda g_, mk_=mk_: g_ * mk_)\n        print(f"prune: {a.prune}% of every big tensor held at zero", flush=True)\n'
def rep(old, new, once=True):
    global s
    assert s.count(old) == 1, (old, s.count(old)); s = s.replace(old, new)
rep("import pipes; return pipes.StreamPipe(", "import pipes; pipes.AXIS['on'] = bool(cfg.get('pipe_axis', 0)); pipes.NOISE.update(dict(zip(('mm', 'droop', 'state'), [float(v) for v in str(cfg.get('pipe_noise', '') or '0,0,0').split(',')])), on=bool(str(cfg.get('pipe_noise', '') or '').strip())); return pipes.StreamPipe(")
rep("pipe_place=int(a.place)", "pipe_place=int(a.place), pipe_axis=int(a.axis_only), pipe_noise=a.pipe_noise")
rep('ap.add_argument("--place", action="store_true"', 'ap.add_argument("--pipe_noise", default="", help="pipes: analog-hardware training noise \'mm,droop,state\' e.g. 0.05,0.005,0.03 (weight mismatch, valve leak, state noise); slow path, training only")\n        ap.add_argument("--axis_only", action="store_true", help="pipes: only the 6 face neighbours + the cell itself (hardware-friendly)")\n        ap.add_argument("--place", action="store_true"')
rep('    opt = torch.optim.AdamW(pg_, lr=a.lr, weight_decay=1e-4', BLK + '    opt = torch.optim.AdamW(pg_, lr=a.lr, weight_decay=1e-4')
rep('ap.add_argument("--axis_only"', 'ap.add_argument("--prune", type=int, default=0, help="train with this PERCENT of every big weight tensor held at zero (magnitude mask from the init weights)")\n        ap.add_argument("--axis_only"')
open(p, "w", encoding="utf8").write(s); print("patched", p)
