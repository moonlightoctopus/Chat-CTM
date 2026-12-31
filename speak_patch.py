import sys
p = sys.argv[1]; s = open(p, encoding='utf8').read()
assert 'speak_w' not in s
def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:60], s.count(old)); s = s.replace(old, new)
# 1. arguments
rep('ap.add_argument("--axis_only"', 'ap.add_argument("--talk", type=int, default=0, help="TALKING head: hidden size of the recurrent speech-sound head (0 = off); needs --motor")\n        ap.add_argument("--speak_w", type=float, default=0.3, help="weight of the sound-of-the-reply loss")\n        ap.add_argument("--speak_mels", default="speech_out/reply_mels.pt", help="reply text -> Piper log-mel (build_reply_mels.py)")\n        ap.add_argument("--speak_detach", type=int, default=0, help="1: the sound loss trains only the talking head (the rest of the brain is untouched)")\n        ap.add_argument("--axis_only"')
# 2. model construction + saved config
rep('n_opsg=cfg.get("pipe_opsg", 0))', 'n_opsg=cfg.get("pipe_opsg", 0), talk=cfg.get("talk", 0))')
rep('pipe_axis=int(a.axis_only), ', 'pipe_axis=int(a.axis_only), talk=a.talk, ')
# 3. global + longer reply window for replies that have sound
rep('TCAP = 0 ', 'SPEAK = {}                                                                  # reply text -> its sound (frames, 40), normalised and at the model frame rate\nTCAP = 0 ')
rep('        n = LATENCY + len(letters) * S + 8\n', '        n = LATENCY + len(letters) * S + 8\n        if SPEAK and reply in SPEAK: n = max(n, LATENCY + len(SPEAK[reply]) + 6)        # the reply window lasts as long as the spoken reply\n')
# 4. load the reply sounds once the statistics are known
rep('    sil = ((st["floor"] - st["mean"]) / st["std"])[None]\n    global EYES', '    sil = ((st["floor"] - st["mean"]) / st["std"])[None]\n    if a.talk and a.speak_w > 0 and os.path.isfile(a.speak_mels):\n        sd_ = torch.load(a.speak_mels); SPEAK.clear()\n        for t_, m_ in sd_.items(): x_ = (m_.float() - st["mean"]) / st["std"]; SPEAK[t_] = F.avg_pool1d(x_.T[None], a.stride, a.stride, ceil_mode=True)[0].T if a.stride > 1 else x_\n        print(f"TALKING: {len(SPEAK)} replies have a spoken version (Piper); sound loss weight {a.speak_w}" + (" (head only)" if a.speak_detach else ""), flush=True)\n    global EYES')
# 5. the loss
rep('        loss = a.predict_w * pred_loss + ce + ', '''        speak_loss = torch.zeros((), device=dev)
        if a.talk and a.speak_w > 0 and SPEAK and getattr(m, "_gm", None) is not None:
            SG_ = torch.zeros(TG.shape[0], TG.shape[1], 40, device=dev); SM_ = torch.zeros(TG.shape[0], TG.shape[1], device=dev)
            for b_, ws_ in enumerate(wins):
                for (p0_, pend_, rend_, reply_, say_) in ws_:
                    if reply_ in SPEAK:
                        r_ = SPEAK[reply_]; s0_ = pend_ + LATENCY; n_ = min(len(r_), TG.shape[1] - s0_)
                        if n_ > 0: SG_[b_, s0_:s0_ + n_] = r_[:n_].to(dev); SM_[b_, s0_:s0_ + n_] = 1.0
            if float(SM_.sum()) > 0:
                if a.speak_detach: m._gm = m._gm.detach(); m._tf = m._tf.detach()
                pm_ = m.talk_forward(torch.cat([torch.zeros_like(SG_[:, :1]), SG_[:, :-1]], 1))
                speak_loss = ((pm_ - SG_).abs().mean(-1) * SM_).sum() / SM_.sum()
                if it % 25 == 0: print(f"   talk-l1 {float(speak_loss):.3f} (reply frames {int(SM_.sum())})", flush=True)
        loss = a.speak_w * speak_loss + a.predict_w * pred_loss + ce + ''')
open(p, 'w', encoding='utf8').write(s); print('speak patched')
