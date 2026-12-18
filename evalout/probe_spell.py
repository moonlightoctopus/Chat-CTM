"""How many practice exposures does a word need before it is spelled right?  'say X.' in a fresh brain, words grouped by how often X was practised.
python evalout/probe_spell.py model.pt"""
import sys, re, random, collections
sys.path.insert(0, ".")
import torch, chat_fast as C, build_und3 as u3, build_und as u1

tot = collections.Counter()
for n in ("data_und.pt", "data_und2.pt", "data_und_words.pt", "data_und3.pt"):
    for m in torch.load(n, map_location="cpu")["meta"]:
        for w in set(re.findall(r"[a-z]+", m["prompt"].lower())): tot[w] += 1
real = sorted({w.lower() for w in u3.more_real() if w.isalpha() and 4 <= len(w) <= 8} | set(u1.NEW_WORDS.split() if isinstance(u1.NEW_WORDS, str) else u1.NEW_WORDS))
g = random.Random(9); torch.manual_seed(0); chat = C.Chat(sys.argv[1], None, False); print(f"{sys.argv[1]}: 'say X' (24 words per group)", flush=True)
for lo, hi, label in ((0, 0, "never practised"), (1, 2, "1-2 times"), (3, 9, "3-9 times"), (10, 49, "10-49 times"), (50, 10**9, "50 or more")):
    pool = [w for w in real if lo <= tot[w] <= hi]; words = g.sample(pool, min(24, len(pool))); ok = 0; eg = []
    for i, w in enumerate(words):
        torch.manual_seed(50 + i); chat.r = C.Runner(chat.m, chat.sil, chat.r.S); out, _ = chat.ask(f"say {w}."); ok += out == w
        if out != w and len(eg) < 5: eg.append(f"{w}->{out}")
    print(f"   {label:16} {ok:2d}/{len(words)}   (such words available: {len(pool)})  wrong e.g. {eg}", flush=True)
chat.close()
