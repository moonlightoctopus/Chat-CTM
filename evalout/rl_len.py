import json, random, sys
sys.path.insert(0, ".")
import torch, stream as S_
st = torch.load("pilot/nUp1.pt", map_location="cpu")["stats"]; S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
sil = (st["floor"] - st["mean"]) / st["std"]
rc = S_.load_items_norm("data_recall.pt", ["v0"], 2, st); items = S_.load_items_norm("data_und.pt", ["v0"], 2, st)
S_.RECALL = dict(pairs=[(rc[i], rc[i + 1]) for i in range(0, len(rc) - 1, 2)], p=1.0, multi=0.5, update=0.25, mix=0.5, episode=True); S_.RECALL["asked"] = {q[2] for _, q in S_.RECALL["pairs"]}
random.seed(1)
L = [len(S_.make_stream(items, sil[None], 3, random, splice=True)[0]) for _ in range(300)]
L.sort(); print("moments per stream: median", L[150], "95%", L[285], "max", L[-1])
