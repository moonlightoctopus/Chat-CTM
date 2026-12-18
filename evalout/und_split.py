"""python evalout/und_split.py ckpt.pt [--nomem] : is it answering from the QUESTION, or taking a shortcut?  Never-practised two-fact sentences, split by WHICH fact is asked about."""
import json, random, re, sys, torch
sys.path.insert(0, ".")
import stream as S_
torch.set_num_threads(6); S_.COT_MAP.update(json.load(open("cot_map_t4y.json" if "--yncot" in sys.argv else "cot_map_t4r.json")))
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
if "--nomem" in sys.argv:
    for k in ("listen.out.weight", "listen.out.bias"): ck["model"][k] = torch.zeros_like(ck["model"][k])
m = S_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); sil = (st["floor"] - st["mean"]) / st["std"]; m.silence.copy_(sil)


def run(items):
    torch.manual_seed(3)
    ss = [S_.make_stream([it], sil[None], 1, S_._Seq([it], 11 + i), splice=False) for i, it in enumerate(items)]
    B = len(ss); T = max(len(x[0]) for x in ss)
    M = torch.stack([torch.cat([x[0], sil[None].expand(T - len(x[0]), -1)]) for x in ss])
    said = [[] for _ in range(B)]; fbc = [S_.NONE] * B; left = [0] * B; prev = [S_.QUIET] * B; x, h = m.zero_state(B, M)
    with torch.no_grad():
        for t in range(T):
            fbv = torch.tensor([fbc[b] if left[b] > 0 else S_.NONE for b in range(B)]); left = [v - 1 for v in left]
            x, h = m.step(x, h, M[:, t], fbv)
            for b, c in enumerate(m.speak_logits(x).argmax(1).tolist()):
                if c != S_.QUIET and c != prev[b]: said[b].append((t, chr(c))); fbc[b], left[b] = c, S_.S
                prev[b] = c
    return [(ss[b][3][0][4], ss[b][3][0][3], "".join(c for t_, c in said[b] if ss[b][3][0][1] <= t_ < ss[b][3][0][2])) for b in range(B)]


for name in [a for a in sys.argv[2:] if not a.startswith("--")] or ("col", "who", "yn"):
    its = S_.load_items_norm(f"data_und_{name}.pt", ["v0"], 2, st)
    rows = run(its); groups = {}; kind = name.replace("far", "")
    if kind == "yn": rows = [(say, " ".join(want.split()[-1:]), " ".join(got.split()[-1:])) for say, want, got in rows]      # (a looked-up value may come first)
    for say, want, got in rows:
        if kind == "yn": g = f"answer is {want.split()[0]}"
        else:
            first = say.split(" and ")[0]
            key = want if " " not in want else want.split()[-1]
            g = ("asked about the FIRST fact" if re.search(rf"\b{key}\b", first) else "asked about the SECOND fact")
        groups.setdefault(g, []).append((say, want, got))
        if kind == "who": groups.setdefault("question type: " + ("who has ..." if "who has" in say else "what does ... have"), []).append((say, want, got))
        if kind == "col": groups.setdefault("question type: " + ("what color is the ... (clue before answer)" if "what color" in say else "what is <colour> (answer before clue)"), []).append((say, want, got))
    tot = sum(w == g for _, w, g in rows) / len(rows)
    print(f"\nund_{name}: exact {tot:.3f} (n={len(rows)})")
    for g, rs in sorted(groups.items()): print(f"   {g}: {sum(w == x for _, w, x in rs) / len(rs):.3f} (n={len(rs)})")
    for say, want, got in random.Random(1).sample(rows, 6): print(f"      '{say}'  want '{want}'  said '{got}'" + ("" if want == got else "   x"))
