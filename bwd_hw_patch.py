import sys
p=sys.argv[1]; s=open(p,encoding='utf8').read()
BLK='    if a.bwd_hw:                                                                     # HARDWARE BACKWARD PASS: noisy / low-bit error signals and weight updates (see bwd_hw.py); forward stays exact\n        import bwd_hw; bwd_hw.apply(m, a.bwd_hw)\n'
anchor='    opt = torch.optim.AdamW(pg_, lr=a.lr'
assert s.count(anchor)==1 and 'bwd_hw' not in s
s=s.replace(anchor,BLK+anchor)
c='ap.add_argument("--axis_only"'; assert s.count(c)==1
s=s.replace(c,'ap.add_argument("--bwd_hw", default="", help="sigma,bits: noisy/low-bit backward pass, e.g. 0.1,6")\n        '+c)
open(p,'w',encoding='utf8').write(s); print('bwd_hw patched')
