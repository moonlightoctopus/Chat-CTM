"""python evalout/check_growgrid.py model.pt [G1] : grow a trained 8^3 brain into a bigger grid and compare its outputs with the original on real questions (teacher forced)."""
import os, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import stream
torch.set_num_threads(6); torch.manual_seed(0)
path = sys.argv[1]; G1 = int(sys.argv[2]) if len(sys.argv) > 2 else 10
ck = torch.load(path, map_location="cpu"); cfg = dict(ck["cfg"], spont=0.0); G0 = cfg["ca_g"]
m0 = stream.build(cfg); m0.load_state_dict(ck["model"]); m0.eval()
m1 = stream.build(dict(cfg, ca_g=G1)); keep = stream.grow_grid(ck["model"], m1.state_dict(), G0, G1); missing = [k for k in m1.state_dict() if k not in keep]
print(f"grown {G0}^3 -> {G1}^3: {len(keep)} tensors carried, not carried: {missing}"); m1.load_state_dict(keep, strict=False); m1.eval()
print("parameters:", sum(p.numel() for p in m0.parameters()), "->", sum(p.numel() for p in m1.parameters()))
stream.STRIDE = 2; stream.S = 2; stream.LATENCY = 12; stream.GAP_SCALE = 1.0
items, st = stream.load_items("data_p16u.pt", ["v0"], 2); sil = ((st["floor"] - st["mean"]) / st["std"])[None]
random.seed(2); torch.manual_seed(2); M, FB, TG, wins = stream.batch(items, sil, 4, 3, 0.0); n = (-M.shape[1]) % 32
if n: M = torch.cat([M, sil[None].expand(4, n, -1)], 1); FB = torch.cat([FB, torch.full((4, n), stream.NONE, dtype=FB.dtype)], 1); TG = torch.cat([TG, torch.full((4, n), -100, dtype=TG.dtype)], 1)
with torch.no_grad(): a = m0(M, FB)[0].float(); b = m1(M, FB)[0].float()
mask = TG >= 0
print(f"max |logit| {float(a.abs().max()):.1f} | mean abs difference on the letter targets {float((a - b).abs()[mask].mean()):.3f} | argmax agreement on the letter targets {float((a.argmax(-1) == b.argmax(-1))[mask].float().mean()):.3f} | correct next letter: old {float((a.argmax(-1) == TG)[mask].float().mean()):.3f}, grown {float((b.argmax(-1) == TG)[mask].float().mean()):.3f}")
