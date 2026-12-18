"""Can the model learn from corrections while 'chatting' without forgetting?  Toy model + toy audio.
   python test_learning.py ctm_cur.pt data_toy.pt"""
import random, sys, time
import torch
import online

ck, data = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("ctm_cur.pt", "data_toy.pt")
m, st = online.load(ck, data)
d = torch.load(data)
norm = lambda x: ((x.float() - st["mean"]) / st["std"])[None]
by = {}
for mel, me in zip(d["mels"], d["meta"]): by[(me["pair"], me["tag"])] = (norm(mel), me["reply"], me["prompt"])
pairs = sorted({p for p, _ in by})
rng = random.Random(0)
TAGS = ("d0", "z0", "dfast")                                 # taught only in d0; z0 = other voice, dfast = faster


def acc(subset, tag):
    return sum(online.reply(m, by[(p, tag)][0]) == by[(p, tag)][1] for p in subset)


base = {p: online.reply(m, by[(p, "d0")][0]) == by[(p, "d0")][1] for p in pairs}
right = [p for p in pairs if base[p]]; wrong = [p for p in pairs if not base[p]]
teach = rng.sample(wrong, 4)
before = {t: acc(right, t) for t in TAGS}
print(f"before: {len(right)}/{len(pairs)} correct in the voice it was taught in. old-knowledge check per voice: {before}")
lam = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
lr = float(sys.argv[4]) if len(sys.argv) > 4 else 0.03
L = online.Learner(m, anchors=[(by[(a, 'd0')][0], by[(a, 'd0')][1]) for a in rng.sample(right, 8)], lam=lam, lr=lr)
for p in teach:
    mel, want, q = by[(p, "d0")]
    said = online.reply(m, mel)
    used = L.teach(mel, want, check=lambda: online.reply(m, mel) == want)
    ok = online.reply(m, mel) == want
    other = [online.reply(m, by[(p, t)][0]) == want for t in ("z0", "dfast")]
    print(f"  {q!r}: said {said!r} -> taught {want!r}: {'learned' if ok else 'NOT learned'} in {used} steps; other voice/speed: {other}")
print(f"after teaching 4: old knowledge kept (d0/z0/dfast): { {t: f'{acc(right, t)}/{len(right)}' for t in TAGS} };  taught sentences right: {acc(teach, 'd0')}/4")
frac = L.sleep(keep=0.3)
print(f"after sleep (kept top {frac:.0%} of changes): old knowledge {acc(right, 'd0')}/{len(right)};  taught {acc(teach, 'd0')}/4")
