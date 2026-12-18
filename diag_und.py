"""python diag_und.py ckpt.pt : WHY does the understanding school fail?  (1) score on PRACTISED sentences of data_und.pt by family (2) what the HEARING head
(the training aid on the middle layer) transcribes for question sentences it knows well, new combinations and 'say <word>'."""
import difflib, json, random, re, sys, torch
import stream as S_

torch.set_num_threads(6)
S_.COT_MAP.update(json.load(open("cot_map_t4r.json")))
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; stride = cfg.get("stride", 1)
S_.STRIDE = stride
if stride > 1: S_.S = max(2, 4 // stride)
S_.LATENCY = 24 // stride
m = S_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); sil = ((st["floor"] - st["mean"]) / st["std"]); m.silence.copy_(sil)
train = S_.load_items_norm("data_und.pt", ["v0"], stride, st)


def family(say):
    if "what color is the" in say or re.search(r"and the \w+ is \w+ what is", say): return "col"
    if "who has" in say or "what does" in say: return "who"
    if re.search(r"say the (first|last) word", say): return "pick"
    if say.startswith("say "): return "say1" if len(say.split()) == 2 else "say2"
    if say.startswith("my ") or say.startswith("i "): return "me"
    return "yn"


g = random.Random(5); fam = {}
for it in train: fam.setdefault(family(it[2]), []).append(it)
print("PRACTISED sentences (free-running, exact reply):")
for f in ("col", "who", "yn", "me", "say1", "say2", "pick"):
    sub = g.sample(fam[f], 60)
    with torch.no_grad(): ex, sim = S_.fitness_eval(m, sub, sil[None], "cpu", reps=1)
    print(f"  {f:5s} exact {ex:.3f}  letter match {sim:.3f}   (practice file holds {len(fam[f])})", flush=True)


def heard_text(item):
    mel, fb, tg, wins = S_.make_stream([item], sil[None], 1, S_._Seq([item], 7), splice=False)
    with torch.no_grad(): hear = m(mel[None], fb[None])[1][0]
    p0, pend = wins[0][0], wins[0][1]
    ids = hear[p0:pend + 40].argmax(-1).tolist(); out, prev = [], None
    for c in ids:
        if c != prev and c < 256: out.append(chr(c))
        prev = c
    return "".join(out)


print("\nWHAT IT HEARS (hearing head, greedy):")
for name, path, n in (("questions it knows (new wordings)", "data_p16u.pt", 40), ("new two-fact sentences", "data_und_col.pt", 40), ("say <word>", "data_und_say.pt", 40)):
    its = S_.load_items_norm(path, ["v0"], stride, st); sub = g.sample(its, min(n, len(its))); sims, words, ex = [], [0, 0], []
    for it in sub:
        h = heard_text(it); s = it[2]; sims.append(difflib.SequenceMatcher(None, h, s).ratio())
        hw = h.split(); words[1] += len(s.split()); words[0] += sum(b.size for b in difflib.SequenceMatcher(None, s.split(), hw).get_matching_blocks())
        if len(ex) < 4: ex.append((s, h))
    print(f"  {name}: letter match {sum(sims) / len(sims):.3f}, words right {words[0] / max(words[1], 1):.3f}")
    for s, h in ex: print(f"      said  '{s}'\n      heard '{h}'")
