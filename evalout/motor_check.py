import sys, torch
sys.path.insert(0, '.'); import stream as S
torch.set_num_threads(4); torch.manual_seed(0)
ck = torch.load('pilot/ctl_c2.pt', map_location='cpu'); cfg = dict(ck['cfg'], spont=0.0); sd = ck['model']; S.STRIDE = 2; S.S = 2; S.LATENCY = 12
a = S.build(cfg); a.load_state_dict(sd); a.eval()
b = S.build(dict(cfg, motor=256)); r = b.load_state_dict(sd, strict=False); b.eval()
mel = torch.randn(2, 150, 40); fb = torch.randint(0, 258, (2, 150))
with torch.no_grad():
    print('warm start identical (training path):', float((a(mel, fb)[0] - b(mel, fb)[0]).abs().max()), '| new parts:', sorted({k.split('.')[0] for k in r.missing_keys}), '| extra params', sum(p.numel() for p in b.parameters()) - sum(p.numel() for p in a.parameters()))
    torch.nn.init.normal_(b.motor_out.weight, 0, 0.5)
    full = b(mel, fb)[0]; x, h = b.zero_state(2, mel); live = []
    for t in range(150): x, h = b.step(x, h, mel[:, t], fb[:, t]); live.append(b.speak_logits(x))
    live = torch.stack(live, 1)
    print('speech area active: whole-timeline vs moment-by-moment max difference', float((full - live).abs().max()), '| logits scale', float(full.abs().max()))
with torch.no_grad():
    fa = a(mel, fb)[0]; x, h = a.zero_state(2, mel); la = []
    for t in range(150): x, h = a.step(x, h, mel[:, t], fb[:, t]); la.append(a.speak_logits(x))
    d0 = (fa - torch.stack(la, 1)).abs(); print('reference (NO speech area): timeline vs moment-by-moment max diff', float(d0.max()), 'mean', float(d0.mean()))
    d1 = (full - live).abs(); print('with speech area: max diff', float(d1.max()), 'mean', float(d1.mean()), '| speech-area part alone:', end=' ')
    feats_full = []; hs = [mel.new_zeros(2, b.C, b.G, b.G, b.G) for _ in range(b.L)]; out = b._chunk(mel, fb, *hs); sp_full = b._speech(out[0], fb, None)[0]
    mh = None; sp_live = []
    for t in range(150): s_, mh = b._speech(out[0][:, t:t + 1], fb[:, t:t + 1], mh); sp_live.append(s_[:, 0])
    print('max diff', float((sp_full - torch.stack(sp_live, 1)).abs().max()))
