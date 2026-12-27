"""GENERAL LANGUAGE practice (2026-12-25, user: it must understand language first; skills come after).
Real children's-story sentences (TinyStories, public) read by Piper in random voices; it writes down what it heard ("write down <sentence>" -> sentence):
open vocabulary hearing + spelling on natural sentences.  Test = sentences from OTHER stories (never practised), words mostly seen, sentences never.
python build_lang.py [n_train] [n_test]  ->  data_lang.pt, data_lang_test.pt"""
import random, re, sys
import data_pipeline as dp
n_tr = int(sys.argv[1]) if len(sys.argv) > 1 else 9000; n_te = int(sys.argv[2]) if len(sys.argv) > 2 else 300
stories = [s.strip() for s in open("corpus/tsv.txt", encoding="utf8").read().split("<|endoftext|>") if len(s.strip()) > 200]
g = random.Random(2025); g.shuffle(stories)
def sents(s):
    out = []
    for x in re.split(r"(?<=[.!?])\s+", s.replace("\n", " ")):
        w = re.sub(r"[^a-z' ]", "", x.lower().replace("-", " ")).replace("'", "").split()
        if 6 <= len(w) <= 12 and re.fullmatch(r"[a-z ]+", " ".join(w)): out.append((x.strip(), " ".join(w)))
    return out
tr, te, seen = [], [], set()
for i, s in enumerate(stories):
    ss = sents(s)
    if i % 10 == 0:
        te += [p for p in ss[:2]]
    else:
        tr += [p for p in ss[:3]]
    if len(tr) >= n_tr and len(te) >= n_te: break
tr, te = tr[:n_tr], te[:n_te]
trset = {w for _, w in tr}; te = [p for p in te if p[1] not in trset]
print(len(tr), "train,", len(te), "test; e.g.", tr[:2], flush=True)
def var(seed):
    r = random.Random(seed); return [dict(voice=f"piper:{r.uniform(0.45, 0.95):.2f}", rate=round(r.uniform(-2.5, 2.5), 2), tag="v0")]
for name, prs, d in (("data_lang_test.pt", te, "wav_lang_te"), ("data_lang.pt", tr, "wav_lang")):
    for k, (raw, w) in enumerate(prs): pass
    # one rendering each, a different random voice per sentence
    items = [(f"write down {raw}", w) for raw, w in prs]
    dp.build(items, name, d, "piper", var(7 if "test" in name else 8))
    print(name, "done", flush=True)
print("LANG DONE", flush=True)
