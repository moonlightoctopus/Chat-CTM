"""GENERAL LANGUAGE 3 (2026-12-26): "what did <name> do?" -> what that sentence says she/he did (a second question TYPE, so it is not only the who-pattern); who-questions about real story sentences.  Two consecutive TinyStories sentences are spoken, then "who <rest of a sentence that starts with a name>?" -> the name.
Open vocabulary, natural word order; test = other stories.   python build_lang2.py [n_train] [n_test]  ->  data_lang3.pt, data_lang3_test.pt"""
import random, re, sys
import data_pipeline as dp
n_tr = int(sys.argv[1]) if len(sys.argv) > 1 else 5000; n_te = int(sys.argv[2]) if len(sys.argv) > 2 else 250
stories = [s.strip() for s in open("corpus/tsv.txt", encoding="utf8").read().split("<|endoftext|>") if len(s.strip()) > 200]
g = random.Random(9191); g.shuffle(stories)
STOP = set("The A An One Once It He She They We I You His Her Their There This That Then Suddenly Maybe But And So When After Every Now Together Let Look Please What Why How Where Who Do Did Can Will If As At In On With From For Soon Later Inside".split())
def clean(x): return " ".join(re.sub(r"[^a-z' ]", "", x.lower().replace("-", " ")).replace("'", "").split())
def pairs_from(s):
    ss = [x.strip() for x in re.split(r"(?<=[.!?])\s+", s.replace("\n", " ")) if x.strip()]
    out = []
    for i in range(len(ss) - 1):
        for j in (i, i + 1):
            w = ss[j].rstrip(".!?").split()
            if len(w) < 4 or len(w) > 11 or not w[0][0].isupper() or w[0] in STOP or not w[0].isalpha(): continue
            if sum(1 for t in w[1:] if t[:1].isupper()) > 0 or "," in ss[j][:-1] or '"' in ss[j]: continue
            ctx = ss[i] + " " + ss[i + 1]
            if len(ctx.split()) > 24 or '"' in ctx: continue
            if not w[1].lower().endswith("ed") or len(w) > 8: continue
            rest = clean(" ".join(w[1:]))
            if not re.fullmatch(r"[a-z ]+", rest) or not re.fullmatch(r"[a-z]+", w[0].lower()): continue
            out.append((ctx, f"what did {w[0].lower()} do?", rest)); break
    return out[:1]
tr, te = [], []
for i, s in enumerate(stories):
    p = pairs_from(s)
    (te if i % 10 == 0 else tr).extend(p)
    if len(tr) >= n_tr and len(te) >= n_te: break
tr, te = tr[:n_tr], te[:n_te]
print(len(tr), "train,", len(te), "test; e.g.", tr[:2], flush=True)
def var(seed):
    r = random.Random(seed); return [dict(voice=f"piper:{r.uniform(0.45, 0.95):.2f}", rate=round(r.uniform(-2.5, 2.5), 2), tag="v0")]
for name, prs, d, sd in (("data_lang3_test.pt", te, "wav_lang3_te", 27), ("data_lang3.pt", tr, "wav_lang3", 28)):
    dp.build([(f"{c} {q}", a) for c, q, a in prs], name, d, "piper", var(sd)); print(name, "done", flush=True)
print("LANG3 DONE", flush=True)
