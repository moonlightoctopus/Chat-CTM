import sys, torch; sys.path.insert(0, '.')
import stream as S
torch.set_num_threads(4)
ck = torch.load('pilot/motor256b.pt', map_location='cpu'); cfg = dict(ck['cfg'], spont=0.0); sd = ck['model']; S.STRIDE = 2; S.S = 2; S.LATENCY = 12
a = S.build(cfg); a.load_state_dict(sd); a.eval()
b = S.build(dict(cfg, pipe_l=8, pipe_hear_at=3)); keep = S.grow_pipes(sd, b.state_dict(), cfg['ca_g']); r = b.load_state_dict(keep, strict=False); b.eval()
torch.manual_seed(0); mel = torch.randn(2, 150, 40); fb = torch.randint(0, 258, (2, 150))
with torch.no_grad(): oa, ob = a(mel, fb), b(mel, fb)
print('6 -> 8 layers: missing', list(r.missing_keys), '| max logit diff mouth', float((oa[0] - ob[0]).abs().max()), 'hearing', float((oa[1] - ob[1]).abs().max()), '| params', sum(p.numel() for p in a.parameters()), '->', sum(p.numel() for p in b.parameters()))
b.fast_core = True; b.train(); oc = b(mel, fb); print('fast core on the 8-layer net: diff', float((oa[0] - oc[0]).abs().max()))
