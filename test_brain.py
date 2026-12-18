"""Mechanics tests for the brain-like steps (geometry drift, downtime keep-big/erase-small, rewiring)."""
import torch
from ctm import CTM

torch.manual_seed(0)
m = CTM(n=160, plastic=True); m.plastic = True
m.silence.zero_()
n = m.n
free = range(m.n_in, n - m.n_fb - m.n_out)

# 1. real forward with co-firing statistics -------------------------------------------------
m.train(); m.track_corr = True
mel = torch.randn(8, 60, 40)
tgt = torch.randint(97, 123, (8, 5))
logits = m(mel, tgt)
rho = m.correlation()
print("1. logits", tuple(logits.shape), " rho range", f"{rho.min():.2f}..{rho.max():.2f}", " P nonzero", int((m.P != 0).sum()), "/", m.E)
assert torch.isfinite(rho).all() and torch.isfinite(logits).all()

# 2. co-firing neurons drift together ------------------------------------------------------
e = next(i for i in range(m.E) if m.src[i].item() != m.dst[i].item() and m.src[i].item() in free and m.dst[i].item() in free)
a, b = m.src[e].item(), m.dst[e].item()
fake = torch.zeros(n, n); fake[a, b] = fake[b, a] = 1.0
fake_stats = (torch.zeros(n), fake * 0 + torch.eye(n) + fake, torch.tensor(1.0))
m._stats = fake_stats
dist = lambda: (m.pos()[a] - m.pos()[b]).norm().item()
d0 = dist()
for _ in range(200): m.move_neurons(eta=0.05)
print(f"2. correlated pair distance {d0:.3f} -> {dist():.3f}  (repulsion floor ~0.05)")
assert 0.03 < dist() < d0
fake_stats = (torch.zeros(n), torch.eye(n) - fake, torch.tensor(1.0)); m._stats = fake_stats
d1 = dist()
for _ in range(100): m.move_neurons(eta=0.05)
print(f"   anti-correlated afterwards: {d1:.3f} -> {dist():.3f}")
assert dist() > d1

# 3. sleep: keep large changes, erase small ones -------------------------------------------
m.P.copy_(torch.randn(m.E) * 0.01); m.P[:50] += 1.0                          # 50 big changes, many tiny ones
W0 = m.W.detach().clone(); fp0 = m.free_pos.detach().clone()
m.dpos.copy_(torch.randn_like(m.dpos) * 0.01); m.dpos[:5] += 0.5
src0 = m.src.clone()
m._stats = (torch.zeros(n), torch.eye(n) * 1.0 + 0.0, torch.tensor(1.0))
info = m.sleep(keep_w=0.05, keep_pos=0.1, rewire_frac=0.1, rho=torch.rand(n, n))
print(f"3. sleep: P after = {int((m.P != 0).sum())} (erased), weights changed {int((m.W != W0).sum())} (~5% of {m.E}),",
      f"neurons moved {int(((m.free_pos - fp0).norm(dim=1) > 0).sum())}/{len(fp0)}, rewired {info['rewired']} edges")
assert (m.P == 0).all() and (m.dpos == 0).all()
assert 0.04 * m.E < (m.W != W0).sum() < 0.3 * m.E
assert (m.src >= 0).all() and (m.src < n).all()
S = m.src.view(n, -1)
dups = sum(len(set(r.tolist())) < len(r) for r in S[:, :m.k_local])
print("   rows with duplicate local inputs after rewiring:", dups, "of", n)
assert dups == 0
print("all brain-step mechanics tests passed")
