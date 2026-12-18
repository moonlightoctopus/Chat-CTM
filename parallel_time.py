"""Parallel-in-time running of the (nonlinear) CA grid: guess the whole path, then improve every moment at once from the previous moment's
current guess (Jacobi fixed-point iteration over time).  Exact once it settles; the question is how many rounds that takes.
python parallel_time.py <ckpt> [chunk]"""
import sys, time, torch, stream
from ca import NONE

ck = torch.load(sys.argv[1], map_location="cpu"); m = stream.build(ck["cfg"]); m.load_state_dict(ck["model"]); m.eval(); st = ck["stats"]
sil = ((st["floor"] - st["mean"]) / st["std"]); m.silence.copy_(sil); m.spont = 0.0
items, _ = stream.load_items("data_p13r.pt", ["v0"])
mel, fb, tg, wins = stream.make_stream(items, sil[None], 3)
T = min(len(mel), int(sys.argv[2]) if len(sys.argv) > 2 else 256); mel, fb = mel[:T][None], fb[:T][None]

def F(xprev, mel_t, fb_t):                                   # one CA moment, batched over any leading dims
    return m.step(xprev, 0.0, mel_t, fb_t)[0]

with torch.no_grad():
    t0 = time.time(); x = torch.zeros(1, m.C, m.G, m.G, m.G); seq = []
    for t in range(T): x = F(x, mel[:, t], fb[:, t]); seq.append(x)
    seq = torch.cat(seq); t_seq = time.time() - t0
    t0 = time.time(); X = torch.zeros(T, m.C, m.G, m.G, m.G); rounds = 0
    while True:
        rounds += 1
        prev = torch.cat([torch.zeros(1, m.C, m.G, m.G, m.G), X[:-1]])
        Xn = F(prev, mel[0], fb[0])                          # all T moments at once
        err = (Xn - seq).abs().max().item(); X = Xn
        if rounds in (1, 2, 5, 10, 20, 40, 80) or err < 1e-4: print(f"   round {rounds:4d}: max difference from step-by-step {err:.2e}  [{time.time() - t0:.2f} s]", flush=True)
        if err < 1e-4 or rounds >= T: break
    print(f"T={T} moments: step-by-step {t_seq:.2f} s; parallel rounds needed {rounds} ({time.time() - t0:.2f} s)")
