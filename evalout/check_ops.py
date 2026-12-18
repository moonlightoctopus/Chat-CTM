"""python evalout/check_ops.py : the OPERAND training aid end to end on a real batch (CPU): model with the ops head, rows from OPS_MAP, loss, backward -> gradient reaches the head and the core.
Also checks that a model WITHOUT the head still returns exactly the same outputs as before (n_ops=0 is inert)."""
import os, sys, json, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn.functional as F
import stream
torch.set_num_threads(4); torch.manual_seed(0)
ck = torch.load("pilot/mp17_5.pt", map_location="cpu"); cfg = dict(ck["cfg"], spont=0.0)
stream.STRIDE = 2; stream.S = 2; stream.LATENCY = 12; stream.GAP_SCALE = 1.0
stream.OPS_MAP.update(json.load(open("cot_map_t4_ops.json")))
m0 = stream.build(cfg); m0.load_state_dict(ck["model"]); m0.train()
m1 = stream.build(dict(cfg, pipe_ops=42)); own = m1.state_dict(); keep = {k: v for k, v in ck["model"].items() if k in own and own[k].shape == v.shape}; m1.load_state_dict(keep, strict=False); m1.train()
print("ops head in m1:", m1.ops is not None, "| in m0:", m0.ops is None)
items, st = stream.load_items("data_math.pt", ["v0"], 2); sil = ((st["floor"] - st["mean"]) / st["std"])[None]
random.seed(1); torch.manual_seed(1); M, FB, TG, wins = stream.batch(items, sil, 3, 3, 0.0); n = (-M.shape[1]) % 32
if n: M = torch.cat([M, sil[None].expand(3, n, -1)], 1); FB = torch.cat([FB, torch.full((3, n), stream.NONE, dtype=FB.dtype)], 1); TG = torch.cat([TG, torch.full((3, n), -100, dtype=TG.dtype)], 1)
class A: aux_span = "full"
rows = stream._ops_rows(wins, TG.shape[1], A()); print("operand rows:", len(rows[0]), "from", sum(len(w) for w in wins), "exchanges;  first/second operand examples:", rows[2][:3].tolist(), rows[3][:3].tolist())
torch.manual_seed(2); o0 = m0(M, FB)
torch.manual_seed(2); o1 = m1(M, FB)
print("outputs identical with/without the head:", all(torch.equal(a, b) for a, b in zip(o0[:2], o1[:2])), "(the two models share the same weights; mouth etc. loaded)")
o_ = m1._ops.float()[rows[0], rows[1]]; loss = F.cross_entropy(o_[:, :21], rows[2]) + F.cross_entropy(o_[:, 21:], rows[3]); loss.backward()
print("ops loss", float(loss), "| grad |head| %.3g | grad |ear| %.3g" % (float(m1.ops.weight.grad.norm()), float(m1.ear.weight.grad.norm())))
