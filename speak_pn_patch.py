import sys
p = sys.argv[1]; s = open(p, encoding='utf8').read()
assert 'speak_pdrop' not in s
old = '                pm_ = m.talk_forward(prev_)\n'
new = '''                if a.speak_pdrop > 0: prev_ = prev_ * (torch.rand(prev_.shape[0], prev_.shape[1], 1, device=dev) >= a.speak_pdrop).float()     # sometimes it does NOT hear its last frame at all: it must say the reply from what it means, not copy the sound it just made
                if a.speak_pnoise > 0: prev_ = prev_ + a.speak_pnoise * torch.randn_like(prev_)                                                  # ... or hears it blurred
                pm_ = m.talk_forward(prev_)
'''
assert s.count(old) == 1; s = s.replace(old, new)
c = 'ap.add_argument("--speak_detach"'; assert s.count(c) == 1
s = s.replace(c, 'ap.add_argument("--speak_pdrop", type=float, default=0.0, help="share of frames where the talking head is given NO previous frame")\n        ap.add_argument("--speak_pnoise", type=float, default=0.0, help="noise added to the previous frame the talking head hears")\n        ' + c)
open(p, 'w', encoding='utf8').write(s); print('speak_pn patched')
