import sys
p=sys.argv[1]; s=open(p,encoding='utf8').read()
old='p_.dim() == 5: p_.mul_(msk_.to(device=p_.device, dtype=p_.dtype))'
new='p_.dim() == 5:\n                    if a.axis_fold: p_[:, :, 1, 1, 1] += (p_ * (1 - msk_.to(device=p_.device, dtype=p_.dtype))).sum(dim=(2, 3, 4))      # fold the 20 off-axis taps into the centre tap (keeps the response to a constant field) before cutting them\n                    p_.mul_(msk_.to(device=p_.device, dtype=p_.dtype))'
assert s.count(old)==1 and 'axis_fold' not in s
s=s.replace(old,new)
c='ap.add_argument("--axis_only"'; assert s.count(c)==1
s=s.replace(c,'ap.add_argument("--axis_fold", type=int, default=0, help="with --axis_only: fold the off-axis taps into the centre tap instead of just cutting them")\n        '+c)
open(p,'w',encoding='utf8').write(s); print('fold patched')
