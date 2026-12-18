"""Does spell.py help what the model says?  (1) every answer of the big ordinary test (data_p16v.pt) before and after correction; (2) 'say X.' through the chat path for never-practised and practised words.
python evalout/probe_spellfix.py model.pt"""
import sys, re, json, random, collections
sys.path.insert(0, ".")
import torch, stream as st_, chat_fast as C, build_und3 as u3, build_und as u1, spell
path = sys.argv[1]; torch.set_num_threads(4)
st_.COT_MAP.clear(); st_.COT_MAP.update(json.load(open("cot_map_t4yv.json")))
ck = torch.load(path, map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
stride = cfg.get("stride", 1); st_.STRIDE = stride; st_.S = 4 if stride == 1 else max(2, 4 // stride); st_.LATENCY = 24 // stride
m = st_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); m.begin()
sil = ((st["floor"] - st["mean"]) / st["std"])[None]; m.silence.copy_(sil[0])
items = st_.load_items_norm("data_p16v.pt", ["v0"], stride, st)
with torch.no_grad(): st_.fitness_eval(m, items, sil, "cpu", reps=2)
n = before = after = fixed = broke = 0; eg = []
for q, r, g in st_.EACHD:
    f = spell.fix(g); n += 1; a, b = g == r, f == r; before += a; after += b; fixed += b and not a; broke += a and not b
    if f != g and len(eg) < 12: eg.append(f"{r!r}: said {g!r} -> {f!r} {'FIXED' if b and not a else 'BROKE' if a and not b else ''}")
print(f"ORDINARY ({n} answers): exact {before / n:.4f} -> {after / n:.4f}  (fixed {fixed}, broke {broke})", flush=True)
print("\n".join("   " + e for e in eg), flush=True)
tot = collections.Counter()
for name in ("data_und.pt", "data_und2.pt", "data_und_words.pt", "data_und3.pt"):
    for x in torch.load(name, map_location="cpu")["meta"]:
        for w in set(re.findall(r"[a-z]+", x["prompt"].lower())): tot[w] += 1
real = sorted({w.lower() for w in u3.more_real() if w.isalpha() and 4 <= len(w) <= 8} | set(u1.NEW_WORDS.split() if isinstance(u1.NEW_WORDS, str) else u1.NEW_WORDS))
g = random.Random(9); torch.manual_seed(0); chat = C.Chat(path, None, False)
for lo, hi, label in ((0, 0, "never practised"), (50, 10**9, "50 or more")):
    pool = [w for w in real if lo <= tot[w] <= hi]; words = g.sample(pool, min(24, len(pool))); a = b = 0; eg = []
    for i, w in enumerate(words):
        torch.manual_seed(50 + i); chat.r = C.Runner(chat.m, chat.sil, chat.r.S); out, info = chat.ask(f"say {w}."); f = spell.fix(out)
        a += out == w; b += f == w
        if f != out and len(eg) < 6: eg.append(f"{w}: said '{out}' -> '{f}'")
    print(f"SAY {label:16}: right {a}/{len(words)} -> {b}/{len(words)}", flush=True)
    for e in eg: print("        ", e)
chat.close()
