import sys
p = sys.argv[1]; s = open(p, encoding='utf8').read()
assert 'speak_ss' not in s
old = '                pm_ = m.talk_forward(torch.cat([torch.zeros_like(SG_[:, :1]), SG_[:, :-1]], 1))\n'
new = '''                prev_ = torch.cat([torch.zeros_like(SG_[:, :1]), SG_[:, :-1]], 1)
                if a.speak_ss > 0:                                           # it hears ITS OWN last frame instead of the true one for this share of the frames (so it learns to carry on from its own sound, not only from a perfect copy)
                    with torch.no_grad(): own_ = m.talk_forward(prev_); own_ = torch.cat([torch.zeros_like(own_[:, :1]), own_[:, :-1]], 1)
                    prev_ = torch.where(torch.rand(prev_.shape[0], prev_.shape[1], 1, device=dev) < a.speak_ss, own_, prev_)
                pm_ = m.talk_forward(prev_)
'''
assert s.count(old) == 1; s = s.replace(old, new)
c = 'ap.add_argument("--speak_detach"'; assert s.count(c) == 1
s = s.replace(c, 'ap.add_argument("--speak_ss", type=float, default=0.0, help="share of frames where the talking head hears its OWN previous frame (scheduled sampling)")\n        ' + c)
open(p, 'w', encoding='utf8').write(s); print('speak_ss patched')
