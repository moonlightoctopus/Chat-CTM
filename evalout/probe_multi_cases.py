"""Which two-fact cases fail?  Same cases as score_multi.py (testbig); keeps the words: do errors follow similar-sounding thing words, or the colour, or the voice/rendering?
python evalout/probe_multi_cases.py model.pt [n_cases]"""
import random, sys, collections, difflib
sys.path.insert(0, "."); sys.path.insert(0, "evalout")
import torch, stream as st_, score_multi as SM
path = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 600
ck = torch.load(path, map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
stride = cfg.get("stride", 1); st_.STRIDE = stride; st_.S = 4 if stride == 1 else max(2, 4 // stride); st_.LATENCY = 24 // stride
m = st_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); m.begin()
sil = ((st["floor"] - st["mean"]) / st["std"])[None]; m.silence.copy_(sil[0])
items = st_.load_items_norm("data_recall_testbig.pt", ["v0"], stride, st)
pairs = [(items[i], items[i + 1]) for i in range(0, len(items), 2)]
g = random.Random(7); triples = []; meta = []
for i, (told, asked) in enumerate(pairs):
    while True:
        t2, a2 = pairs[g.randrange(len(pairs))]
        if a2[2] != asked[2] and t2[2] != told[2]: break
    f = g.random() < 0.5; triples.append([told, t2, asked] if f else [t2, told, asked]); meta.append((f, told[2], t2[2], asked[1], a2[1]))
idx = list(range(len(triples)))[:N]
res = []
with torch.no_grad():
    for c in range(0, len(idx), 150): res += SM.run(m, [triples[i] for i in idx[c:c + 150]], sil)
print(f"{path}: {sum(res) / len(res):.3f} of {len(res)}")
kind = collections.Counter(); sim_fail = []; sim_ok = []
col = lambda say: say.rstrip(".").split()[-1]
for r, i in zip(res, idx):
    f, told_say, other_say, right_reply, other_reply = meta[i]
    x = " ".join(told_say.split()[:-1]); y = " ".join(other_say.split()[:-1])
    s = difflib.SequenceMatcher(None, x, y).ratio()
    (sim_ok if r else sim_fail).append(s); kind[("asked fact told first" if f else "asked fact told last", "right" if r else "wrong")] += 1
print({k: v for k, v in sorted(kind.items())})
print(f"similarity of the two thing-phrases: failures {sum(sim_fail) / max(1, len(sim_fail)):.2f} (n={len(sim_fail)}), successes {sum(sim_ok) / max(1, len(sim_ok)):.2f} (n={len(sim_ok)})")
hi = [(r, i) for r, i in zip(res, idx) if difflib.SequenceMatcher(None, " ".join(meta[i][1].split()[:-1]), " ".join(meta[i][2].split()[:-1])).ratio() >= 0.6]
print(f"pairs whose two thing-phrases look alike (ratio >= .6): {len(hi)}, right {sum(r for r, _ in hi) / max(1, len(hi)):.3f}; others right {sum(r for r, i in zip(res, idx) if (r, i) not in hi) / max(1, len(idx) - len(hi)):.3f}")
