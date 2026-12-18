"""Test-time spontaneous-firing sweep: python spont_sweep.py ckpt data_unseen.pt tag [levels...]  (same streams, same noise seed for every level)"""
import sys, random, torch
from stream import build, load_items, evaluate
torch.set_num_threads(4)
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
m = build(cfg); m.load_state_dict(ck["model"]); m.eval(); sil = ((st["floor"] - st["mean"]) / st["std"]); m.silence.copy_(sil)
items, _ = load_items(sys.argv[2], [sys.argv[3]], cfg.get("stride", 1))
levels = [float(x) for x in sys.argv[4:]] or [0.0, 0.01, 0.03, 0.1, 0.3]
for sp in levels:
    m.spont = sp; torch.manual_seed(1)
    ex, sim, eg = evaluate(m, items, sil[None], n=24)
    print(f"spont {sp:5.2f}: exact {ex:.2f} sim {sim:.3f}  e.g. {eg[:150]}", flush=True)
