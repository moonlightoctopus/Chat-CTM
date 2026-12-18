import sys, time, torch
from stream import build
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
m = build(cfg); m.load_state_dict(ck["model"]); m.eval(); sil = ((st["floor"] - st["mean"]) / st["std"]); m.silence.copy_(sil)
for th in (1, 2, 4):
    torch.set_num_threads(th); x, h = m.zero_state(1, sil[None]); fb = torch.full((1,), 257)
    with torch.no_grad():
        for _ in range(30): x, h = m.step(x, h, sil[None] + 0.3 * torch.randn(1, 40), fb); m.speak_logits(x).argmax(1)
        t = time.time(); n = 300
        for _ in range(n): x, h = m.step(x, h, sil[None] + 0.3 * torch.randn(1, 40), fb); int(m.speak_logits(x).argmax(1))
    print(f"threads {th}: {(time.time()-t)/n*1000:.2f} ms per moment  (real time needs <= 10 ms)")
