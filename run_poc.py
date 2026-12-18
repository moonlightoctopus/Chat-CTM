"""Proof of concept: classify the ORDER of three tones from a raw, noisy, time-warped waveform.
No tokens, no frames: one float per time step goes in. Needs memory (the answer is only read
after the sound has ended), so it exercises loops + leaky dynamics.   CPU only."""
import sys, time, math
import torch
import torch.nn.functional as Fn
from soup import Soup3D

torch.set_num_threads(6)
PERMS = torch.tensor([[0, 1, 2], [0, 2, 1], [1, 0, 2], [2, 1, 0]])
PERIODS = torch.tensor([3.5, 6.0, 10.0])


SEG = (50, 70)


def make_batch(B, T=260, gen=None, noise=0.3):
    cls = torch.randint(4, (B,), generator=gen)
    start = torch.randint(5, 16, (B, 1), generator=gen)
    lens = torch.randint(SEG[0], SEG[1] + 1, (B, 3), generator=gen)
    e = torch.cat([start, start + torch.cumsum(lens, 1)], 1)          # (B,4) boundaries
    t = torch.arange(T)[None, :]
    seg = sum((t >= e[:, i:i + 1]).long() for i in range(4))          # 0 pre,1-3 tones,4 post
    active = ((seg >= 1) & (seg <= 3)).float()
    fid = PERMS[cls].gather(1, (seg - 1).clamp(0, 2))
    f = active / PERIODS[fid]
    phase = 2 * math.pi * f.cumsum(1) + 2 * math.pi * torch.rand(B, 1, generator=gen)
    amp = 0.8 + 0.4 * torch.rand(B, 1, generator=gen)
    u = active * amp * torch.sin(phase) + noise * torch.randn(B, T, generator=gen)
    return u, cls


@torch.no_grad()
def evaluate(model, n=256, seed=123, T=260):
    gen = torch.Generator().manual_seed(seed)
    u, y = make_batch(n, T, gen)
    out = []
    for i in range(0, n, 64):
        lg, _ = model(u[i:i + 64]); out.append(lg)
    lg = torch.cat(out)
    return (lg.argmax(1) == y).float().mean().item()


def train(model, iters, B=16, lr=4e-3, log=25):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    gen = torch.Generator().manual_seed(0)
    t0 = time.time(); run_l = run_a = 0
    for it in range(1, iters + 1):
        u, y = make_batch(B, gen=gen)
        lg, _ = model(u)
        loss = Fn.cross_entropy(lg, y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        run_l += loss.item(); run_a += (lg.argmax(1) == y).float().mean().item()
        if it % log == 0:
            print(f"  it {it:4d} loss {run_l/log:.3f} acc {run_a/log:.2f}  [{time.time()-t0:.0f}s]", flush=True)
            run_l = run_a = 0


if __name__ == "__main__":
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    plastic = (sys.argv[2] != "static") if len(sys.argv) > 2 else True
    torch.manual_seed(0)
    m = Soup3D(n=96, plastic=plastic)
    print(f"plastic={plastic}  params={sum(p.numel() for p in m.parameters())}")
    train(m, iters)
    print("held-out accuracy:", evaluate(m))
    torch.save(m.state_dict(), f"soup_{'plastic' if plastic else 'static'}.pt")

