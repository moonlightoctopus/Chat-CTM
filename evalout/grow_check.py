import sys, torch
sys.path.insert(0, '.'); import stream as S
torch.set_num_threads(4)
ck = torch.load('pilot/ctl_c2.pt', map_location='cpu'); cfg = ck['cfg']; sd = ck['model']; S.STRIDE = 2; S.S = 2; S.LATENCY = 12
a = S.build(dict(cfg, spont=0.0)); a.load_state_dict(sd); a.eval()
for C in (16, 20):
    b = S.build(dict(cfg, ca_c=C, spont=0.0)); keep = S.grow_pipes(sd, b.state_dict(), cfg['ca_g']); r = b.load_state_dict(keep, strict=False); b.eval()
    torch.manual_seed(0); mel = torch.randn(2, 300, 40); fb = torch.full((2, 300), S.NONE)
    with torch.no_grad(): oa = a(mel, fb); ob = b(mel, fb)
    print(f'C {cfg["ca_c"]} -> {C}: params {sum(p.numel() for p in a.parameters())} -> {sum(p.numel() for p in b.parameters())} | missing {list(r.missing_keys)} | max logit difference: mouth {float((oa[0]-ob[0]).abs().max()):.2e}, hearing {float((oa[1]-ob[1]).abs().max()):.2e}')
