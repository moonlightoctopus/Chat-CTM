import sys
p = sys.argv[1]; s = open(p, encoding='utf8').read()
assert 'talk_att' not in s
def rep(old, new):
    global s
    assert s.count(old) == 1, old; s = s.replace(old, new)
rep('talk=cfg.get("talk", 0))', 'talk=cfg.get("talk", 0), talk_att=cfg.get("talk_att", 0))')
rep('talk=a.talk, pipe_noise', 'talk=a.talk, talk_att=a.talk_att, pipe_noise')
rep('SG_ = torch.zeros(TG.shape[0], TG.shape[1], 40, device=dev); SM_ = torch.zeros(TG.shape[0], TG.shape[1], device=dev)',
    'SG_ = torch.zeros(TG.shape[0], TG.shape[1], 40, device=dev); SM_ = torch.zeros(TG.shape[0], TG.shape[1], device=dev); AM_ = torch.zeros(TG.shape[0], TG.shape[1], dtype=torch.bool, device=dev)')
rep('if n_ > 0: SG_[b_, s0_:s0_ + n_] = r_[:n_].to(dev); SM_[b_, s0_:s0_ + n_] = 1.0',
    'if n_ > 0: SG_[b_, s0_:s0_ + n_] = r_[:n_].to(dev); SM_[b_, s0_:s0_ + n_] = 1.0; AM_[b_, s0_:min(TG.shape[1], s0_ + len(reply_) * S + S + 2)] = True')
rep('                pm_ = m.talk_forward(prev_)\n', '                m._amask = AM_\n                pm_ = m.talk_forward(prev_)\n')
c = 'ap.add_argument("--speak_detach"'; assert s.count(c) == 1
s = s.replace(c, 'ap.add_argument("--talk_att", type=int, default=0, help="1: the talking head attends over the letters it writes (the speech outlasts the letters)")\n        ' + c)
open(p, 'w', encoding='utf8').write(s); print('talk_att patched')
