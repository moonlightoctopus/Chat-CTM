import sys
p = sys.argv[1]; s = open(p, encoding='utf8').read()
assert 'speak_rt' not in s
def rep(old, new):
    global s
    assert s.count(old) == 1, old; s = s.replace(old, new)
rep('        speak_loss = torch.zeros((), device=dev)\n', '        speak_loss = torch.zeros((), device=dev); rt_loss = torch.zeros((), device=dev)\n')
old = '                speak_loss = ((pm_ - SG_).abs().mean(-1) * SM_).sum() / SM_.sum()\n'
new = old + '''                if a.speak_rt > 0:                                       # ROUND TRIP: the model's own hearing reads the sound the head just made; the CTC error flows back into the head (and the ear)
                    M2_ = torch.where(SM_[..., None] > 0, pm_.to(M.dtype), M)
                    with torch.autocast(device_type=dev, dtype=(torch.float16 if a.amp16 else torch.bfloat16), enabled=((a.amp or a.amp16) and dev == 'cuda')):
                        hl_ = m(M2_, torch.full_like(FB, NONE))[1].float()
                    lp_ = F.log_softmax(hl_, -1); sg_, tg_, il_, tl_ = [], [], [], []
                    for b_, ws_ in enumerate(wins):
                        for (p0_, pend_, rend_, reply_, say_) in ws_:
                            if reply_ in SPEAK and len(reply_) > 0:
                                s0_ = pend_ + LATENCY; n_ = min(len(SPEAK[reply_]), TG.shape[1] - s0_)
                                if n_ > 0: sg_.append(lp_[b_, s0_:s0_ + n_]); il_.append(n_); y_ = torch.tensor(list(reply_.encode("latin1"))); tg_.append(y_); tl_.append(len(y_))
                    if sg_:
                        L_ = max(il_); seg_ = torch.stack([F.pad(x_, (0, 0, 0, L_ - len(x_))) for x_ in sg_], 1)
                        rt_loss = F.ctc_loss(seg_, torch.cat(tg_).to(dev), torch.tensor(il_), torch.tensor(tl_), blank=256, zero_infinity=True)
                        if it % 25 == 0: print(f"   round-trip ctc {float(rt_loss):.3f}", flush=True)
'''
rep(old, new)
rep('loss = a.speak_w * speak_loss +', 'loss = a.speak_rt * rt_loss + a.speak_w * speak_loss +')
c = 'ap.add_argument("--speak_detach"'; assert s.count(c) == 1
s = s.replace(c, 'ap.add_argument("--speak_rt", type=float, default=0.0, help="weight of the ROUND-TRIP loss: the model\'s own ear reads the sound the talking head makes (CTC against the reply text), error flows back into the head")\n        ' + c)
open(p, 'w', encoding='utf8').write(s); print('speak_rt patched')
