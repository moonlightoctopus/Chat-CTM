"""Do regions form around the inputs/outputs?  python look_inside.py ckpt data.pt tag
Runs the pipes brain on streams, records per-cell activity (mean |tanh(h)| over signals) while LISTENING, SPEAKING, IDLE, per layer."""
import sys, random, torch, numpy as np
import pipes
from stream import build, load_items, make_stream
import stream as S_
torch.set_num_threads(2)
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
m = build(cfg); m.load_state_dict(ck["model"]); m.eval(); sil = ((st["floor"] - st["mean"]) / st["std"])[None]
items, _ = load_items(sys.argv[2], [sys.argv[3]]); G, C, L = m.G, m.C, m.L
rng = random.Random(3); acc = {ph: [np.zeros((G, G, G)) for _ in range(L)] for ph in ("listen", "speak", "idle")}; cnt = {ph: 0 for ph in acc}
valve = [np.zeros(G) for _ in range(L)]; nv = 0
with torch.no_grad():
    for _ in range(10):
        mel, fb, tg, wins = make_stream(items, sil, 3, rng)
        phase = np.array(["idle"] * len(mel), dtype=object)
        for (p0, pend, rend, reply, _) in wins:
            phase[p0:pend] = "listen"; phase[pend + S_.LATENCY: rend - 8] = "speak"
        x = m._input(mel[None], fb[None]); hs0 = torch.zeros(1, C, G, G, G)
        for li, lay in enumerate(m.layers):
            a, b = lay.gates(x.reshape(-1, C, G, G, G)); T = len(mel)
            h = pipes.LinScan.apply(a.view(1, T, *a.shape[1:]), b.view(1, T, *b.shape[1:]), hs0)
            x = x + torch.tanh(h); act = torch.tanh(h).abs().mean(2)[0].numpy()          # (T, Gz, Gy, Gx)
            for ph in acc: acc[ph][li] += act[phase == ph].sum(0)
            valve[li] += a.view(1, T, *a.shape[1:]).mean((0, 1, 3, 4))[:, :, :].mean((1, 2)).numpy() if False else a.view(T, C, G, G, G).mean((0, 1, 3, 4)).numpy()
        for ph in cnt: cnt[ph] += int((phase == ph).sum())
        nv += 1
for ph in acc:
    for li in range(L): acc[ph][li] /= max(cnt[ph], 1)
np.savez("look_inside.npz", **{f"{ph}_{li}": acc[ph][li] for ph in acc for li in range(L)})
print("moments:", cnt)
print("\nmean activity by depth z (rows = layer, cols = z=0..G-1; z=0 is the EAR face; mouth reads all depths)")
for ph in ("idle", "listen", "speak"):
    print(f"-- {ph}")
    for li in range(L): print(f"   layer {li}: " + " ".join(f"{v:.3f}" for v in acc[ph][li].mean((1, 2))))
print("\nvalve openness a (1 = holds forever) by z, per layer")
for li in range(L): print(f"   layer {li}: " + " ".join(f"{v/nv:.2f}" for v in valve[li]))
def rough(u):                                                                         # neighbour correlation of a map: do similar cells sit next to each other?
    z = (u - u.mean()) / (u.std() + 1e-9); n = [(z[1:] * z[:-1]).mean(), (z[:, 1:] * z[:, :-1]).mean(), (z[:, :, 1:] * z[:, :, :-1]).mean()]; return float(np.mean(n))
print("\nCLUSTERING of role maps (neighbour correlation: 0 = random speckle, 1 = smooth blobs)")
for li in range(L):
    d1 = acc["listen"][li] - acc["idle"][li]; d2 = acc["speak"][li] - acc["idle"][li]
    sh = np.random.RandomState(0).permutation(d1.ravel()).reshape(d1.shape)
    print(f"   layer {li}: listen-idle {rough(d1):.2f} | speak-idle {rough(d2):.2f} | shuffled baseline {rough(sh):.2f} | listen/speak overlap corr {np.corrcoef(d1.ravel(), d2.ravel())[0,1]:.2f}")
print("\nWhere are the top 5% most listen-driven / speak-driven cells? (mean z, y, x; uniform would be 3.5)")
for li in range(L):
    for nm in ("listen", "speak"):
        d = acc[nm][li] - acc["idle"][li]; thr = np.quantile(d, 0.95); idx = np.argwhere(d >= thr).mean(0)
        print(f"   layer {li} {nm}: z {idx[0]:.1f} y {idx[1]:.1f} x {idx[2]:.1f}", end=" |")
    print()
