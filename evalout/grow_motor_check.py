import sys, torch
sys.path.insert(0, '.'); import stream as S
torch.set_num_threads(4)
ck = torch.load('pilot/motor256b.pt', map_location='cpu'); cfg = dict(ck['cfg'], spont=0.0); sd = ck['model']; S.STRIDE = 2; S.S = 2; S.LATENCY = 12
a = S.build(cfg); a.load_state_dict(sd); a.eval()
b = S.build(dict(cfg, ca_c=16)); keep = S.grow_pipes(sd, b.state_dict(), cfg['ca_g']); r = b.load_state_dict(keep, strict=False); b.eval()
torch.manual_seed(0); mel = torch.randn(2, 200, 40); fb = torch.randint(0, 258, (2, 200))
with torch.no_grad(): print('motor', cfg.get('motor'), '| grown 12->16 with speech area: missing', list(r.missing_keys), '| max logit difference', float((a(mel, fb)[0] - b(mel, fb)[0]).abs().max()))
