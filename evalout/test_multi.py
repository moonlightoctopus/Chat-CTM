import sys, random, torch
sys.path.insert(0, ".")
import stream as S_
S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
st = torch.load("pilot/nRg1.pt", map_location="cpu")["stats"]; sil = ((st["floor"] - st["mean"]) / st["std"])[None]
rc = S_.load_items_norm("data_recall_test.pt", ["v0"], 2, st); others = S_.load_items_norm("data_und_col.pt", ["v0"], 2, st)[:20]
pairs = [(rc[i], rc[i + 1]) for i in range(0, len(rc), 2)]
for multi in (0.0, 1.0):
    S_.RECALL = dict(pairs=pairs, p=1.0, asked={q[2] for _, q in pairs})
    if multi: S_.RECALL["multi"] = multi
    g = random.Random(3); n2 = bad = 0; lens = []
    for k in range(300):
        x = S_.make_stream(others, sil, 3, g); w = x[3]; lens.append(len(x[0]))
        asked = [i for i, v in enumerate(w) if v[4] in S_.RECALL["asked"]]
        told = [v for v in w[:asked[0]] if v[3] == "okay"]
        n2 += len(told) == 2; bad += len({v[4] for v in told}) != len(told)
    print(f"recall_multi {multi}: streams with two facts before the question {n2}/300, same fact twice {bad}, stream length mean {sum(lens) / len(lens):.0f} max {max(lens)}")
    print("   example:", [v[4] for v in w])
