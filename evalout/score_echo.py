"""python evalout/score_echo.py ckpt.pt : what does the model SAY for held-out single words vs new word pairs vs practised ones, and what did the hearing head HEAR?"""
import difflib, json, random, sys, torch
sys.path.insert(0, ".")
import stream as S_

torch.set_num_threads(6)
S_.COT_MAP.update(json.load(open("cot_map_t4r.json")))
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; stride = cfg.get("stride", 1)
S_.STRIDE = stride
if stride > 1: S_.S = max(2, 4 // stride)
S_.LATENCY = 24 // stride
m = S_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); sil = ((st["floor"] - st["mean"]) / st["std"]); m.silence.copy_(sil)


def run(items):
    """one exchange per stream, all stepped together -> [(prompt, wanted, said, heard)]"""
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
    out = []
    for b in range(B):
        mel, fb, tg, wins = ss[b]; p0, pend, rend, reply, say = wins[0]
        with torch.no_grad(): hear = m(mel[None], fb[None])[1][0]
        ids = hear[p0:pend + 40].argmax(-1).tolist(); hs, pv = [], None
        for c in ids:
            if c != pv and c < 256: hs.append(chr(c))
            pv = c
        out.append((say, reply, "".join(c for t_, c in said[b] if pend <= t_ < rend), "".join(hs)))
    return out


def report(name, rows, show=14):
    n = len(rows)
    ex = sum(g == r for _, r, g, _ in rows) / n; sim = sum(difflib.SequenceMatcher(None, g, r).ratio() for _, r, g, _ in rows) / n
    hsim = sum(difflib.SequenceMatcher(None, h, s).ratio() for s, _, _, h in rows) / n
    hex_ = sum(r in h for _, r, _, h in rows) / n
    print(f"\n{name}: n={n}  said exact {ex:.3f}  said letter match {sim:.3f} | hearing head letter match {hsim:.3f}, wanted reply appears whole in what it heard {hex_:.3f}")
    for s, r, g, h in rows[:show]: print(f"   asked '{s}'  heard '{h}'  said '{g}'")


its = S_.load_items_norm("data_und_say.pt", ["v0"], stride, st)
rows = run(its)
single = [r for r in rows if len(r[1].split()) == 1]; pairs = [r for r in rows if len(r[1].split()) > 1]
report("40 NEVER-PRACTISED single words (x2)", single)
report("new pairs of two words", pairs, 8)
tr = S_.load_items_norm("data_und_words.pt", ["v0"], stride, st)
report("PRACTISED sentences", run(random.Random(2).sample(tr, 60)), 6)
