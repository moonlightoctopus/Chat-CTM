import sys, time, torch
from stream import build
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = dict(ck["cfg"], spont=0.0); st = ck["stats"]
m = build(cfg); m.load_state_dict(ck["model"]); m.eval(); sil = ((st["floor"] - st["mean"]) / st["std"]); m.silence.copy_(sil)
torch.manual_seed(0); frames = [sil[None] + 0.3 * torch.randn(1, 40) for _ in range(400)]; fbs = [torch.full((1,), 257 if t % 7 else 100 + t % 20, dtype=torch.long) for t in range(400)]
th = int(sys.argv[2]) if len(sys.argv) > 2 else 1; torch.set_num_threads(th)
with torch.no_grad():
    x, h = m.zero_state(1, sil[None]); ref = []
    t0 = time.time()
    for t in range(400): x, h = m.step(x, h, frames[t], fbs[t]); ref.append(m.speak_logits(x))
    print(f"plain step : {(time.time()-t0)/400*1000:.2f} ms per moment")
    t0 = time.time(); fn, hs = m.make_live(); print(f"compile {time.time()-t0:.1f}s")
    for t in range(40): hs, _ = fn(hs, frames[t], fbs[t])
    hs = torch.zeros_like(hs); out = []; t0 = time.time()
    for t in range(400): hs, lg = fn(hs, frames[t], fbs[t]); out.append(lg)
    print(f"compiled   : {(time.time()-t0)/400*1000:.2f} ms per moment  ({th} thread)")
    d = max((a - b).abs().max().item() for a, b in zip(ref, out)); same = sum(int(a.argmax() == b.argmax()) for a, b in zip(ref, out))
    print(f"max logit difference {d:.2e}; same decision {same}/400")
