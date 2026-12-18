"""In the practice conversations with 2+ told sentences: is the right answer in the NEWEST told sentence?"""
import random, sys, collections
sys.path.insert(0, ".")
import torch, stream as S_
st = torch.load("pilot/nUp1.pt", map_location="cpu")["stats"]; S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
sil = (st["floor"] - st["mean"]) / st["std"]
rc = S_.load_items_norm("data_recall.pt", ["v0"], 2, st); items = S_.load_items_norm("data_und.pt", ["v0"], 2, st)[:200]
pairs = [(rc[i], rc[i + 1]) for i in range(0, len(rc) - 1, 2)]
norm = lambda x: x.lower().strip(" .?!")
for mix, first in ((0.0, 0.5), (0.5, 0.5), (0.5, 0.67), (0.0, 0.85)):
    S_.RECALL = dict(pairs=pairs, p=1.0, multi=0.5, update=0.25, mix=mix, first=first, episode=True); S_.RECALL["asked"] = {q[2] for _, q in pairs}
    rng = random.Random(5); c = collections.Counter()
    for _ in range(3000):
        w = S_.make_stream(items, sil[None], 3, rng, splice=True)[3]
        told = [norm(x[4]) for x in w if x[3] == "okay"]; ans = [norm(x[3]) for x in w if x[3] != "okay"]
        hit = [j for j, t_ in enumerate(told) if ans and ans[-1].split()[-1] in t_.split()]
        if len(told) < 2 or len(hit) != 1: continue
        i = hit[0]; c["newest" if i == len(told) - 1 else "older"] += 1
    n = c["newest"] + c["older"]; print(f"mix {mix} first {first}: of {n} conversations with 2+ facts, the newest one is the answer in {c['newest'] / max(n, 1):.0%}")
