"""What the EAR itself writes (hearing head, greedy) against what the speech area says.  Based on probe_spell. How many practice exposures does a word need before it is spelled right?  'say X.' in a fresh brain, words grouped by how often X was practised.
python evalout/probe_spell.py model.pt"""
import sys, re, random, collections
sys.path.insert(0, ".")
import torch, chat_fast as C, build_und3 as u3, build_und as u1

tot = collections.Counter()
for n in ("data_und.pt", "data_und2.pt", "data_und_words.pt", "data_und3.pt"):
    for m in torch.load(n, map_location="cpu")["meta"]:
        for w in set(re.findall(r"[a-z]+", m["prompt"].lower())): tot[w] += 1
real = sorted({w.lower() for w in u3.more_real() if w.isalpha() and 4 <= len(w) <= 8} | set(u1.NEW_WORDS.split() if isinstance(u1.NEW_WORDS, str) else u1.NEW_WORDS))
g = random.Random(9); torch.manual_seed(0); chat = C.Chat(sys.argv[1], None, False); m = chat.m; got = []
real_step = m.listen.step
def spy(*a):
    p = a[4][0]; best = int(p.argmax()); got.append(256 if float(1 - p.sum()) > float(p[best]) else best); return real_step(*a)
m.listen.step = spy
def ctc(x): return "".join(chr(c) for i, c in enumerate(x) if c != 256 and (i == 0 or c != x[i - 1]))
print(f"{sys.argv[1]}: ear's own letters vs the reply (24 words per group)", flush=True)
for lo, hi, label in ((0, 0, "never practised"), (50, 10**9, "50 or more")):
    pool = [w for w in real if lo <= tot[w] <= hi]; words = g.sample(pool, min(24, len(pool))); ear = say = both = 0; eg = []
    for i, w in enumerate(words):
        torch.manual_seed(50 + i); chat.r = C.Runner(m, chat.sil, chat.r.S); got.clear(); out, info = chat.ask(f"say {w}.")
        q = int(info.split("question ")[1].split()[0]) + max(2, C.GAP // chat.stride) + 6
        heard = ctc(got[:q]).strip(); h = heard.split()[-1] if heard.split() else ""
        ear += h == w; say += out == w; both += h == w or out == w
        if len(eg) < 8: eg.append(f"{w}: ear '{heard}' / said '{out}'")
    print(f"   {label:16} ear right {ear:2d}/{len(words)} | said right {say:2d} | either {both}")
    for e in eg: print("        ", e)
chat.close()
