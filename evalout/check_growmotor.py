"""python evalout/check_growmotor.py model.pt [H1] : widen the speech area of a trained model and check that it still gives the same outputs, and that the new units get gradients."""
import os, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn.functional as F
import stream
torch.set_num_threads(6); torch.manual_seed(0)
path = sys.argv[1]; H1 = int(sys.argv[2]) if len(sys.argv) > 2 else 512
ck = torch.load(path, map_location="cpu"); cfg = dict(ck["cfg"], spont=0.0); H0 = cfg["motor"]
m0 = stream.build(cfg); m0.load_state_dict(ck["model"]); m0.eval()
m1 = stream.build(dict(cfg, motor=H1)); own = m1.state_dict(); keep = {k: v for k, v in ck["model"].items() if k in own and own[k].shape == v.shape}; keep.update(stream.grow_motor(ck["model"], own, H0, H1))
miss = [k for k in own if k not in keep]; print(f"widened {H0} -> {H1}: not carried over: {miss}"); m1.load_state_dict(keep, strict=False); m1.eval()
stream.STRIDE = 2; stream.S = 2; stream.LATENCY = 12; stream.GAP_SCALE = 1.0
items, st = stream.load_items("data_p16u.pt", ["v0"], 2); sil = ((st["floor"] - st["mean"]) / st["std"])[None]
random.seed(2); torch.manual_seed(2); M, FB, TG, wins = stream.batch(items, sil, 4, 3, 0.0); n = (-M.shape[1]) % 32
if n: M = torch.cat([M, sil[None].expand(4, n, -1)], 1); FB = torch.cat([FB, torch.full((4, n), stream.NONE, dtype=FB.dtype)], 1); TG = torch.cat([TG, torch.full((4, n), -100, dtype=TG.dtype)], 1)
with torch.no_grad(): a = m0(M, FB)[0].float(); b = m1(M, FB)[0].float()
print(f"max |logit difference| old vs widened: {float((a - b).abs().max()):.2e} (logit scale {float(a.abs().max()):.1f})")
m1.train(); o = m1(M, FB)[0].float(); loss = F.cross_entropy(o.reshape(-1, 257), TG.reshape(-1), ignore_index=-100); loss.backward()
gi = m1.motor.weight_ih_l0.grad; go = m1.motor_out.weight.grad
print(f"gradient reaches the NEW units: |d weight_ih (new rows)| {float(gi[H0:H1].norm()):.3g} (old rows {float(gi[:H0].norm()):.3g}) | |d motor_out (new columns)| {float(go[:, H0:].norm()):.3g}")
