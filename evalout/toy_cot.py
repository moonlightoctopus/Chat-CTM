"""python evalout/toy_cot.py [format ...] [--steps N] [--seed S]
TOY test of how to write down arithmetic so that a small recurrent net really COMPUTES it (generalises to operand combinations it never practised).
A character GRU reads the question text and writes the reply letter by letter (like ChatCTM's speech area, minus the ears).  Same questions / same held-out
combinations as the math school (chat_synth18: train combos, held combos).  Formats of the reply:
  plain  : 'five'
  count  : 'three four five'                  (count up b steps from a; the net must silently know when to stop)
  tally  : 'two three one four zero five'     (every step says the steps still LEFT and the new value; stops at 'zero'; last word = answer)
  tally2 : 'three two four one five zero'     (value first, then steps left; the answer is the second-last word -> score the word before 'zero')
  tally4 : 'two plus three three two four one five zero five' (the problem restated in a fixed form, then tally3: every later step only needs the last words it said)
  tally3 : 'three two four one five zero five' (tally2 + the answer repeated: the LAST word is the answer, like the other formats)
Score = last word (tally2: word before the last) right, on (a) held-out combinations, (b) practised combinations in unseen lead-ins."""
import os, random, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn as nn, torch.nn.functional as F
import chat_synth8, chat_synth18 as m18

NUMS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()


def reply(fmt, k, ops):
    if k == "sum2": a, b = ops; val = lambda i: a + i; ans = a + b
    elif k == "minus": a, b = ops; val = lambda i: a - i; ans = a - b
    else: (a,) = ops; b = a; val = lambda i: a + i; ans = 2 * a
    if fmt == "tally4":                                                     # say the problem in a fixed form first, then work it out step by step from what was just said
        head = f"{NUMS[a]} plus {NUMS[b]}" if k == "sum2" else f"{NUMS[a]} minus {NUMS[b]}" if k == "minus" else f"double {NUMS[a]}"
        if b == 0: return head + " " + NUMS[ans]
        return head + " " + " ".join(f"{NUMS[val(i)]} {NUMS[b - i]}" for i in range(1, b + 1)) + " " + NUMS[ans]
    if fmt == "plain" or b == 0: return NUMS[ans]
    if fmt == "count": return " ".join(NUMS[val(i)] for i in range(1, b + 1))
    if fmt == "tally": return " ".join(f"{NUMS[b - i]} {NUMS[val(i)]}" for i in range(1, b + 1))
    if fmt == "tally2": return " ".join(f"{NUMS[val(i)]} {NUMS[b - i]}" for i in range(1, b + 1))
    if fmt == "tally3": return " ".join(f"{NUMS[val(i)]} {NUMS[b - i]}" for i in range(1, b + 1)) + " " + NUMS[ans]      # value, steps left ... and the answer once more at the very end
    raise ValueError(fmt)


def answer_of(fmt, text):
    w = text.split()
    if not w: return ""
    return w[-2] if fmt == "tally2" and len(w) >= 2 else w[-1]


def dataset(per_fact, seed, held, leads, p_lead):
    r = random.Random(seed); out = []
    for k, temps, rep, ops, fill in m18._items(held):
        if k not in ("sum2", "minus", "double"): continue
        for _ in range(per_fact):
            q = m18._phrase(r, temps, fill, leads, [], p_lead) if leads is not None else r.choice(temps).format(**fill)
            out.append((clean(q), k, ops))
    return out


CH = " abcdefghijklmnopqrstuvwxyz'|."
IDX = {c: i for i, c in enumerate(CH)}


class Net(nn.Module):
    def __init__(s, h=192, L=2):
        super().__init__(); s.emb = nn.Embedding(len(CH), 48); s.gru = nn.GRU(48, h, L, batch_first=True); s.out = nn.Linear(h, len(CH))
    def forward(s, x, hx=None):
        y, hx = s.gru(s.emb(x), hx); return s.out(y), hx


def encode(q, rep):
    p = [IDX[c] for c in q + "|"]; r = [IDX[c] for c in rep + "."]
    return p, r


def batchify(rows, fmt):
    seqs = []
    for q, k, ops in rows:
        p, r = encode(q, reply(fmt, k, ops)); seqs.append((p, r))
    T = max(len(p) + len(r) for p, r in seqs); x = torch.zeros(len(seqs), T, dtype=torch.long); y = torch.full((len(seqs), T), -1, dtype=torch.long)
    for i, (p, r) in enumerate(seqs):
        s = p + r; x[i, :len(s)] = torch.tensor(s)
        y[i, len(p) - 1:len(s) - 1] = torch.tensor(r)                       # predict reply letters (and the final '.') from the previous letter
    return x, y


@torch.no_grad()
def generate(net, rows, maxlen=130):
    net.eval(); xs = [torch.tensor([IDX[c] for c in q + "|"]) for q, _, _ in rows]; res = []
    for i in range(0, len(xs), 64):
        chunk = xs[i:i + 64]; T = max(len(x) for x in chunk); B = len(chunk)
        # right-align the prompts so the last prompt letter ('|') is at the same position for every row (left padding with spaces is harmless text-wise)
        X = torch.full((B, T), IDX[" "], dtype=torch.long)
        for j, x in enumerate(chunk): X[j, T - len(x):] = x
        lo, hx = net(X); cur = lo[:, -1].argmax(-1); outs = [[] for _ in range(B)]; done = [False] * B
        for _ in range(maxlen):
            for j in range(B):
                if not done[j]:
                    c = CH[cur[j].item()]
                    if c == ".": done[j] = True
                    else: outs[j].append(c)
            if all(done): break
            lo, hx = net(cur[:, None], hx); cur = lo[:, -1].argmax(-1)
        res += ["".join(o).strip() for o in outs]
    net.train(); return res


def score(net, rows, fmt):
    gen = generate(net, rows); ok = chain = 0
    for (q, k, ops), g in zip(rows, gen):
        want = reply(fmt, k, ops)
        ok += answer_of(fmt, g) == answer_of(fmt, want); chain += g == want
    return ok / len(rows), chain / len(rows), gen


def run(fmt, steps, seed, bs=48, lr=2e-3, hidden=192):
    torch.manual_seed(seed); random.seed(seed)
    train = dataset(24, 5, False, m18.TRAIN_LEADS, 0.55)
    unseen = dataset(2, 6, False, m18.KEPT, 1.0)
    held = dataset(6, 7, True, m18.TRAIN_LEADS, 0.4)
    net = Net(h=hidden); opt = torch.optim.Adam(net.parameters(), lr=lr); t0 = time.time()
    for st in range(1, steps + 1):
        for g in opt.param_groups: g["lr"] = lr * (0.05 + 0.95 * 0.5 * (1 + __import__("math").cos(3.14159 * st / steps)))
        x, y = batchify(random.sample(train, bs), fmt)
        lo, _ = net(x); loss = F.cross_entropy(lo.reshape(-1, len(CH)), y.reshape(-1), ignore_index=-1)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if st % 500 == 0 or st == steps:
            tr = random.sample(train, 150); a, c, _ = score(net, tr, fmt)
            ua, uc, _ = score(net, unseen[:200], fmt); ha, hc, gen = score(net, held[:200], fmt)
            print(f"[{fmt:6s} H{hidden} seed {seed}] step {st:5d} loss {loss.item():.3f} | train final {a:.3f} chain {c:.3f} | unseen-lead final {ua:.3f} chain {uc:.3f} | HELD-OUT combos final {ha:.3f} chain {hc:.3f} | {time.time() - t0:.0f}s", flush=True)
    for (q, k, ops), g in list(zip(held, gen))[:4]: print(f"      held: {q!r} -> {g!r}   (want {reply(fmt, k, ops)!r})")
    # breakdown of the HELD-OUT combinations: by question kind and by number of steps b
    allh = dataset(6, 7, True, m18.TRAIN_LEADS, 0.4); _, _, gall = score(net, allh, fmt); by = {}
    for (q, k, ops), g in zip(allh, gall):
        b = ops[1] if k != "double" else ops[0]; ok_ = answer_of(fmt, g) == answer_of(fmt, reply(fmt, k, ops))
        for key in (k, f"steps {min(b, 10) if b < 10 else '10+'}"): by.setdefault(key, []).append(ok_)
    print("      HELD-OUT by kind / steps:", " | ".join(f"{k} {sum(v) / len(v):.2f} (n={len(v)})" for k, v in sorted(by.items())), flush=True)
    torch.save(net.state_dict(), os.path.join(os.path.dirname(os.path.abspath(__file__)), f"toy_{fmt}_s{seed}_h{hidden}.pt"))
    return ha


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("TOY_THREADS", "2")))
    fmts = [a for a in sys.argv[1:] if a in ("plain", "count", "tally", "tally2", "tally3", "tally4")] or ["plain", "count", "tally"]
    steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 3000
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 1
    print("train/unseen/held sizes:", len(dataset(24, 5, False, m18.TRAIN_LEADS, 0.55)), len(dataset(2, 6, False, m18.KEPT, 1.0)), len(dataset(6, 7, True, m18.TRAIN_LEADS, 0.4)), flush=True)
    hidden = int(sys.argv[sys.argv.index("--hidden") + 1]) if "--hidden" in sys.argv else 192
    for f in fmts: run(f, steps, seed, hidden=hidden)
