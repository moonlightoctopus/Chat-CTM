"""Judge an always-on model on ALL the unseen phrasings (not a 12-sample guess), with a breakdown by question KIND.
   python eval_unseen.py ckpt.pt [data_p16u.pt] [tag=v0] [--show]
Each exchange is run in one free-running stream (3 exchanges per stream, like training); prints exact / letter-match overall and per kind, and with --show every answer."""
import sys, random, difflib, re, collections, torch
import stream as S_
from stream import build, load_items, make_stream, run_live
torch.set_num_threads(2)
REPS = int(sys.argv[sys.argv.index('--reps') + 1]) if '--reps' in sys.argv else 1
trainp = sys.argv[sys.argv.index("--train") + 1] if "--train" in sys.argv else None
cotp = sys.argv[sys.argv.index("--cot") + 1] if "--cot" in sys.argv else None                 # counting-style arithmetic (build_cot_map.py): a chain is right when its LAST word is
args = [a for a in sys.argv[1:] if not a.startswith("--") and a != trainp and a != cotp and a != (sys.argv[sys.argv.index("--reps") + 1] if "--reps" in sys.argv else None)]
if cotp:
    import json; S_.COT_MAP.update(json.load(open(cotp)))
ck = torch.load(args[0], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; stride = cfg.get("stride", 1)
data = args[1] if len(args) > 1 else "data_p16u.pt"; tag = args[2] if len(args) > 2 else "v0"
S_.STRIDE = stride
if stride > 1: S_.S = max(2, 4 // stride)
S_.LATENCY = 24 // stride
m = build(cfg); m.load_state_dict(ck["model"]); m.eval(); sil = ((st["floor"] - st["mean"]) / st["std"]); m.silence.copy_(sil)
items, _ = load_items(data, [tag], stride)
try:
    import chat_synth16; c2 = lambda q: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", q.lower())).strip(); kmap = {c2(q): k for q, k in chat_synth16.kind_of().items()}
except Exception: kmap = {}


class Seq:                                   # a 'rng' that hands make_stream the exchanges in a fixed order
    def __init__(self, seq, seed): self.seq, self.r = list(seq), random.Random(seed)
    def choice(self, items): return self.seq.pop(0)
    def randint(self, a, b): return self.r.randint(a, b)
    def uniform(self, a, b): return self.r.uniform(a, b)
    def gauss(self, a, b): return self.r.gauss(a, b)


per = collections.defaultdict(list); rows = []; CH = [0, 0, 0]
aux_hit = collections.Counter(); aux_n = 0; kind_hit = 0; kind_n = 0; top1_ok = {}
if trainp and getattr(m, "aux", None) is not None:                          # does it UNDERSTAND the question?  read the answer classifier just before it starts to answer
    tr_items, _ = load_items(trainp, ["v0", "v1", "v2"], stride); ans = {r: i for i, r in enumerate(sorted({r_ for _, r_, _ in tr_items}))}
if getattr(m, "kind", None) is not None and kmap:
    KIND_LIST = sorted(set(kmap.values()))
with torch.no_grad():
  for rep in range(REPS):
    torch.manual_seed(1000 + rep)                                           # same noise every time we judge a checkpoint (repeat with --reps N to average over noise)
    for i in range(0, len(items), 3):
        grp = items[i:i + 3]
        mel, fb, _, wins = make_stream(items, sil[None], len(grp), Seq(grp, i))
        said = run_live(m, mel, sil[None])
        if (trainp and getattr(m, "aux", None) is not None) or (getattr(m, "kind", None) is not None and kmap):
            m.train(); outs = m(mel[None], fb[None]); m.eval(); lat = S_.LATENCY
            for (p0, pend, rend, reply, say) in wins:
                lo, hi = pend + max(1, lat - 6), min(pend + lat, mel.shape[0])
                if trainp and getattr(m, "aux", None) is not None and reply in ans:
                    top = outs[2][0, lo:hi].softmax(-1).mean(0).topk(5).indices.tolist(); aux_n += 1
                    for kk in (1, 5): aux_hit[kk] += int(ans[reply] in top[:kk])
                    top1_ok[say] = (ans[reply] == top[0])
                if getattr(m, "kind", None) is not None and kmap and say in kmap:
                    kind_n += 1; kind_hit += int(KIND_LIST[int(outs[-1][0, lo:hi].softmax(-1).mean(0).argmax())] == kmap[say])
        for (p0, pend, rend, reply, say) in wins:
            got = "".join(c for t, c in said if pend <= t < rend); sim = difflib.SequenceMatcher(None, got, reply).ratio()
            k = kmap.get(say, "?"); chain = bool(cotp) and S_._is_chain(reply); ok = (got.split()[-1:] == reply.split()[-1:]) if chain else (got == reply)
            if chain: CH[0] += 1; CH[1] += ok; CH[2] += got == reply
            per[k].append((ok, sim)); rows.append((k, say, reply, got if not ok else reply))
allr = [x for v in per.values() for x in v]
print(f"{args[0]}: {len(allr)} unseen phrasings | exact {sum(e for e, _ in allr) / len(allr):.3f} | letter match {sum(s for _, s in allr) / len(allr):.3f}")
print("per kind (n, exact, match): " + " | ".join(f"{k} {len(v)} {sum(e for e, _ in v) / len(v):.2f} {sum(s for _, s in v) / len(v):.2f}" for k, v in sorted(per.items())))
if cotp and CH[0]: print(f"COUNTING answers: {CH[0]} | final answer right {CH[1] / CH[0]:.3f} | whole chain right {CH[2] / CH[0]:.3f}")
if aux_n: print(f"UNDERSTANDING (answer classifier before it speaks): top-1 {aux_hit[1] / aux_n:.3f}, top-5 {aux_hit[5] / aux_n:.3f} over {aux_n} unseen questions whose answer it has seen  (free-running exact above = how often it actually SAYS it)")
if kind_n: print(f"UNDERSTANDING (question-kind classifier): {kind_hit / kind_n:.3f} over {kind_n}")
if top1_ok:                                                                  # does it SAY what it understood?
    ok = [e for k_, say_, rep_, got_ in rows if say_ in top1_ok and top1_ok[say_] for e in [got_ == rep_]]; bad = [e for k_, say_, rep_, got_ in rows if say_ in top1_ok and not top1_ok[say_] for e in [got_ == rep_]]
    fails = [(rep_, got_, say_) for k_, say_, rep_, got_ in rows if say_ in top1_ok and top1_ok[say_] and got_ != rep_]
    if "--fails" in sys.argv: print("understood but NOT said (want -> got):", " | ".join(f"{w!r}->{g!r}" for w, g, _ in fails[:40]))
    print(f"SAYS WHAT IT UNDERSTOOD: when the answer classifier is right ({len(ok)} questions) it says exactly that answer {sum(ok) / max(len(ok), 1):.2f} of the time; when the classifier is wrong ({len(bad)}) it is exact {sum(bad) / max(len(bad), 1):.2f}")
if "--show" in sys.argv:
    for k, say, reply, got in sorted(rows): print(f"  [{k:9s}] {say[:46]:46s} want {reply!r:26s} got {got!r}")
