"""GENERAL LANGUAGE 3 (2026-12-27): human-written reading questions (SQuAD v1.1, CC BY-SA 4.0).  The sentence that holds the answer is spoken, then the human question -> the short answer (<=4 words).
Test = other Wikipedia ARTICLES than train.   python build_squad.py [n_train] [n_test]  ->  data_squad.pt, data_squad_test.pt  (needs corpus/squad_train.json)"""
import json, random, re, sys
import data_pipeline as dp
n_tr = int(sys.argv[1]) if len(sys.argv) > 1 else 6000; n_te = int(sys.argv[2]) if len(sys.argv) > 2 else 300
data = json.load(open("corpus/squad_train.json", encoding="utf8"))["data"]
def clean(x): return " ".join(re.sub(r"[^a-z0-9' ]", " ", x.lower().replace("-", " ")).replace("'", "").split())
def items(art):
    out = []
    for p in art["paragraphs"]:
        sents = re.split(r"(?<=[.!?])\s+", p["context"]); 
        for q in p["qas"][:1]:
            a = q["answers"][0]; pos = a["answer_start"]; off = 0
            if len(a["text"].split()) > 4 or len(q["question"].split()) > 14: continue
            for s in sents:
                if off <= pos < off + len(s) + 1:
                    if 6 <= len(s.split()) <= 25 and a["text"].lower() in s.lower():
                        out.append((clean(s), clean(q["question"]), clean(a["text"])))
                    break
                off += len(s) + 1
    return out
g = random.Random(99); idx = list(range(len(data))); g.shuffle(idx)
te_art = set(idx[:max(8, len(idx) // 12)])
tr, te = [], []
for i in idx:
    (te if i in te_art else tr).extend(items(data[i]))
g.shuffle(tr); g.shuffle(te); tr, te = tr[:n_tr], te[:n_te]
print(len(tr), "train,", len(te), "test; e.g.", tr[:2], flush=True)
def var(seed):
    r = random.Random(seed); return [dict(voice=f"piper:{r.uniform(0.45, 0.95):.2f}", rate=round(r.uniform(-2.5, 2.5), 2), tag="v0")]
for name, prs, d, sd in (("data_squad_test.pt", te, "wav_squad_te", 21), ("data_squad.pt", tr, "wav_squad", 22)):
    dp.build([(f"{c} {q}", a) for c, q, a in prs], name, d, "piper", var(sd)); print(name, "done", flush=True)
print("SQUAD DONE", flush=True)
