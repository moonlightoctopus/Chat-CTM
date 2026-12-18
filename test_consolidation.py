"""Does 'downtime' pruning (keep large slow changes, erase small ones) keep what use taught?
Uses the trained static model; slow Hebbian trace P accumulates while the model processes a stream."""
import torch, run_poc
from soup import Soup3D

run_poc.SEG = (50, 70)
T = 260
orig = run_poc.make_batch
run_poc.make_batch = lambda B, T_=0, gen=None, noise=0.3: orig(B, T, gen, noise)

def fresh(eta):
    m = Soup3D(n=96, plastic=False)
    m.load_state_dict(torch.load("soup_static.pt"))
    m.slow_eta = eta
    return m

print("slow_eta | base acc | after use (P full) | keep 10% | keep 1% | P nonzero | |P|max / |W|max")
for eta in [0.01, 0.05, 0.2]:
    m = fresh(eta)
    base = run_poc.evaluate(m, T=T)
    gen = torch.Generator().manual_seed(7)
    m.slow_learn = True
    with torch.no_grad():
        for _ in range(20):
            u, _y = run_poc.make_batch(32, T, gen)
            m(u)
    m.slow_learn = False
    full = run_poc.evaluate(m, T=T)
    ratio = (m.P.abs().max() / m.W.abs().max()).item()
    P0 = m.P.clone()
    res = []
    for kf in (0.10, 0.01):
        m.P.copy_(P0)
        m.consolidate(kf)
        res.append(run_poc.evaluate(m, T=T))
    m.P.copy_(P0)
    print(f"{eta:8} | {base:.3f} | {full:.3f} | {res[0]:.3f} | {res[1]:.3f} | {(P0 != 0).float().mean():.2f} | {ratio:.2f}")
