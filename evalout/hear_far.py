"""python evalout/hear_far.py ckpt.pt : on never-practised WORDS, does the hearing head get the word the answer needs?  (practised sentences alongside for scale)"""
import difflib, json, random, sys, torch
sys.path.insert(0, ".")
import stream as S_
torch.set_num_threads(6); S_.COT_MAP.update(json.load(open("cot_map_t4r.json")))
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
m = S_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); sil = (st["floor"] - st["mean"]) / st["std"]; m.silence.copy_(sil)
FILL = {"the", "is", "a", "and", "you", "have", "your", "name", "like", "i", "my", "what", "who", "has", "do", "does", "color", "yes", "no"}


def heard(items):
    ss = [S_.make_stream([it], sil[None], 1, S_._Seq([it], 11 + i), splice=False) for i, it in enumerate(items)]
    out = []
    for mel, fb, tg, wins in ss:
        p0, pend, rend, reply, say = wins[0]
        with torch.no_grad(): hear = m(mel[None], fb[None])[1][0]
        hs, pv = [], None
        for c in hear[p0:pend + 20].argmax(-1).tolist():
            if c != pv and c < 256: hs.append(chr(c))
            pv = c
        out.append((say, reply, "".join(hs)))
    return out


for path in ("data_und_farcol.pt", "data_und_farwho.pt", "data_und2.pt"):
    its = S_.load_items_norm(path, ["v0"], 2, st)
    rows = heard(random.Random(2).sample(its, min(40, len(its))))
    sim = sum(difflib.SequenceMatcher(None, h, s).ratio() for s, _, h in rows) / len(rows)
    need = [(w, h) for s, r, h in rows for w in r.split() if w not in FILL]
    got = sum(w in h.split() for w, h in need) / max(1, len(need))
    near = sum(max([difflib.SequenceMatcher(None, w, x).ratio() for x in h.split()] or [0]) for w, h in need) / max(1, len(need))
    print(f"{path}: hearing letter match {sim:.3f} | word needed for the answer heard exactly {got:.3f}, closest heard word match {near:.3f} (n={len(need)})")
    for s, r, h in rows[:6]: print(f"   said to it '{s}'\n      heard   '{h}'")
