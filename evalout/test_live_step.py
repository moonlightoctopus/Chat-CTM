"""Does the compiled one-moment function give the same numbers as the ordinary step?  python evalout/test_live_step.py model.pt"""
import sys
sys.path.insert(0, ".")
import torch
from stream import build
from ca import NONE
torch.set_num_threads(1)
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = dict(ck["cfg"], spont=0.0); m = build(cfg); m.load_state_dict(ck["model"]); m.eval(); m.begin()
sil = (ck["stats"]["floor"] - ck["stats"]["mean"]) / ck["stats"]["std"]; m.silence.copy_(sil)
torch.manual_seed(1); frames = torch.randn(60, 40)
with torch.no_grad():
    live, hs = m.make_live(1); st = m.zero_state(1, sil[None]); worst = []; again = m.zero_state(1, sil[None]); rep = 0.0
    for t, f in enumerate(frames):
        fb = torch.full((1,), NONE)
        st = m.step(st[0], st[1], f[None], fb); a = m.speak_logits(st[0])
        again = m.step(again[0], again[1], f[None], fb); rep = max(rep, float((m.speak_logits(again[0]) - a).abs().max()))
        hs, b = live(hs, f[None], fb); worst.append(float((a - b).abs().max()))
print(f"ordinary step against itself: {rep:.1e} | against the compiled one: moment 1 {worst[0]:.2e}, moment 2 {worst[1]:.2e}, moment 60 {worst[-1]:.2e} (size of the numbers ~{float(a.abs().mean()):.2f})")
print("layout: rates", getattr(m, "rates", None), "| step extras:", [k for k in ("listen", "hear_area", "lang", "inner", "ear2", "aux") if getattr(m, k, None) is not None])
