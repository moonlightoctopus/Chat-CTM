"""which is right, the fast core or the cumprod reference?  CPU, trained weights: both in float32 against a float64 truth"""
import sys, copy; sys.path.insert(0, '.')
import torch, torch.nn.functional as F, pipes_fast, stream
torch.set_num_threads(4); torch.manual_seed(0)
ck = torch.load('pilot/motor256b.pt', map_location='cpu'); cfg = dict(ck['cfg'], spont=0.0, motor=0, pipe_aux=0, pipe_kind=0, pipe_chunk=int(__import__('os').environ.get('CHUNK', 32)))
ref = stream.build(cfg); ref.load_state_dict({k: v for k, v in ck['model'].items() if k in ref.state_dict()}, strict=False); ref.ckpt = False; fast = copy.deepcopy(ref); fast.fast_core = True
B, T = 2, 96; mel = torch.randn(B, T, 40); fb = torch.randint(0, 258, (B, T)); tgt = torch.randint(0, 257, (B, T))
def grads(m, double):
    m = copy.deepcopy(m)
    if double: m = m.double()
    m.train(); o = m(mel.double() if double else mel, fb)
    l = F.cross_entropy(o[0].double().reshape(-1, 257), tgt.reshape(-1)) + 0.5 * F.cross_entropy(o[1].double().reshape(-1, 257), tgt.reshape(-1)); l.backward()
    return float(l), {n: p.grad.double() for n, p in m.named_parameters() if p.grad is not None}
lt, truth = grads(ref, True)
for nm, m, dbl in (('cumprod reference fp32', ref, False), ('fast core fp32 (torch twin)', fast, False), ('fast core fp64', fast, True)):
    l, g = grads(m, dbl)
    err = {n: float((g[n] - truth[n]).abs().max() / truth[n].abs().max().clamp(min=1e-30)) for n in g}
    worst = sorted(err.items(), key=lambda kv: -kv[1])[:4]
    print(f'{nm:30s} loss diff {abs(l - lt):.1e} | worst grad errors vs fp64 truth: ' + ', '.join(f'{k} {v:.1e}' for k, v in worst))
with torch.no_grad():
    x = fast._input(mel, fb); fr = []
    for lay in fast.layers:
        a, b = lay.gates(x.reshape(B * T, 12, 8, 8, 8)); fr.append(float((a < 0.05).float().mean())); a2 = a.clamp(min=0.05).view(B, T, *a.shape[1:]); h = stream_h = None
        import pipes; h = pipes.scan_cumprod(a2, b.view(B, T, *b.shape[1:]), torch.zeros(B, 12, 8, 8, 8)); x = x + torch.tanh(h)
print('share of valves below the 0.05 clamp, per layer:', [round(v, 3) for v in fr])
