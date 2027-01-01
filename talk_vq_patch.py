import sys
p = sys.argv[1]; s = open(p, encoding='utf8').read()
assert 'talk_vq' not in s
def rep(old, new):
    global s
    assert s.count(old) == 1, old; s = s.replace(old, new)
rep('talk=cfg.get("talk", 0), talk_att=cfg.get("talk_att", 0))', 'talk=cfg.get("talk", 0), talk_att=cfg.get("talk_att", 0), talk_vq=cfg.get("talk_vq", 0))')
rep('talk=a.talk, talk_att=a.talk_att, pipe_noise', 'talk=a.talk, talk_att=a.talk_att, talk_vq=a.talk_vq, pipe_noise')
rep('SPEAK = {}                                                                  # reply text',
'''def init_code_(m, K, dev):                                                  # k-means of the 20 ms sound frames of all spoken replies -> the K "sound shapes" the head chooses from
    fr = torch.cat([v.float() for v in SPEAK.values()]).to(dev); g = torch.Generator().manual_seed(0)
    c = fr[torch.randperm(len(fr), generator=g)[:K].to(dev)].clone()
    for _ in range(12):
        idx = torch.cat([torch.cdist(ch, c).argmin(1) for ch in fr.split(50000)]); sm = torch.zeros_like(c).index_add_(0, idx, fr); cnt = torch.zeros(K, device=dev).index_add_(0, idx, torch.ones(len(fr), device=dev))
        c = torch.where(cnt[:, None] > 0, sm / cnt.clamp(min=1)[:, None], c)
    m.t_code.copy_(c); m.t_code_ready.fill_(1); print(f"TALKING: codebook of {K} sound shapes from {len(fr)} frames", flush=True)
SPEAK = {}                                                                  # reply text''')
rep("            if float(SM_.sum()) > 0:\n                if a.speak_detach:",
    "            if float(SM_.sum()) > 0:\n                if a.talk_vq and float(m.t_code_ready) == 0: init_code_(m, a.talk_vq, dev)\n                if a.speak_detach:")
rep("                prev_ = torch.cat([torch.zeros_like(SG_[:, :1]), SG_[:, :-1]], 1)\n",
"""                if a.talk_vq:
                    with torch.no_grad(): tq_ = torch.cdist(SG_.reshape(-1, 40), m.t_code).argmin(1).view(SG_.shape[:2]); SG_q = m.t_code[tq_]
                else: SG_q = SG_
                prev_ = torch.cat([torch.zeros_like(SG_q[:, :1]), SG_q[:, :-1]], 1)
""")
rep("with torch.no_grad(): own_ = m.talk_forward(prev_); own_ =", "with torch.no_grad(): own_ = m.talk_forward(prev_); own_ = (m.t_code[own_.argmax(-1)] if a.talk_vq else own_); own_ =")
rep("                speak_loss = ((pm_ - SG_).abs().mean(-1) * SM_).sum() / SM_.sum()\n",
"""                if a.talk_vq: speak_loss = (F.cross_entropy(pm_.reshape(-1, pm_.shape[-1]).float(), tq_.reshape(-1), reduction='none').view(SM_.shape) * SM_).sum() / SM_.sum()
                else: speak_loss = ((pm_ - SG_).abs().mean(-1) * SM_).sum() / SM_.sum()
""")
c = 'ap.add_argument("--speak_detach"'; assert s.count(c) == 1
s = s.replace(c, 'ap.add_argument("--talk_vq", type=int, default=0, help="K>0: the talking head CHOOSES one of K sound shapes (k-means codebook of the Piper frames, cross-entropy) instead of regressing the mel")\n        ' + c)
open(p, 'w', encoding='utf8').write(s); print('talk_vq patched')
