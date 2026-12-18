"""python evalout/check_kgrow.py [model.pt] [k] : a k3 pipes brain grown to a wider neighbourhood (zero-padded kernels) must give the same outputs.  Also times one CPU forward+backward of each."""
import os, sys, time, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn.functional as F
import stream
path = sys.argv[1] if len(sys.argv) > 1 else "pilot/mp17_5.pt"; K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
torch.set_num_threads(4); torch.manual_seed(0)
ck = torch.load(path, map_location="cpu"); cfg = dict(ck["cfg"], spont=0.0)
m3 = stream.build(cfg); m3.load_state_dict(ck["model"]); m3.eval()
m5 = stream.build(dict(cfg, ca_k=K)); own = m5.state_dict(); sd = ck["model"]; keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
for k_, v_ in sd.items():                                       # the very same rule as in stream.py train()
    if k_ in own and own[k_].shape != v_.shape and v_.dim() == 5 and own[k_].dim() == 5 and own[k_].shape[:2] == v_.shape[:2] and all(a_ >= b_ and (a_ - b_) % 2 == 0 for a_, b_ in zip(own[k_].shape[2:], v_.shape[2:])):
        w_ = torch.zeros_like(own[k_]); w_[(slice(None), slice(None)) + tuple(slice((a_ - b_) // 2, (a_ - b_) // 2 + b_) for a_, b_ in zip(own[k_].shape[2:], v_.shape[2:]))] = v_; keep[k_] = w_
missing = [k for k in own if k not in keep]; print(f"k5 model: {len(keep)} tensors carried over, {len(missing)} not carried: {missing[:6]}")
m5.load_state_dict(keep, strict=False); m5.eval()
stream.STRIDE = 2; stream.S = 2; stream.LATENCY = 12; stream.GAP_SCALE = 1.0
items, st = stream.load_items("data_p16u.pt", ["v0"], 2); sil = ((st["floor"] - st["mean"]) / st["std"])[None]
random.seed(3); torch.manual_seed(3); M, FB, TG, wins = stream.batch(items, sil, 2, 2, 0.0); n = (-M.shape[1]) % 32
if n: M = torch.cat([M, sil[None].expand(2, n, -1)], 1); FB = torch.cat([FB, torch.full((2, n), stream.NONE, dtype=FB.dtype)], 1)
print("input", tuple(M.shape))
res = {}
for name, m in (("k3", m3), ("k%d" % K, m5)):
    t0 = time.time()
    with torch.no_grad(): o = m(M, FB)
    res[name] = o[0].float(); print(f"{name}: forward {time.time() - t0:.1f}s", flush=True)
a, b = res["k3"], res["k%d" % K]; print(f"max |logit difference| k3 vs k{K}: {float((a - b).abs().max()):.2e}   (logit scale {float(a.abs().max()):.1f})")
