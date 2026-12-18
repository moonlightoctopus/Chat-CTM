"""Developmental training of the CTM - like a child, in stages (one voice throughout):
  1 HEAR        the network only listens to sound and learns to anticipate it (no replies, no text).
  2 UNDERSTAND  after listening it must say back, in text, what it heard: single words first, then sentences.  This is
                the comprehension test - it does not answer, it shows what it understood.  Training only: when chatting
                it just hears and replies.
  3 TALK        the output side learns to produce sentences from text alone (no sound).
  4 LEARN       real conversations, introduced in small batches.  After every batch there is a test; what it fails is
                repeated together with similar examples (feedback) until it passes; earlier material is re-tested so it
                is not forgotten; and downtime ('sleep': neurons move, weak synapses are replaced) is only kept if a test
                shows it did no harm.
   python train_dev.py data_sapi3.pt --words words_sapi.pt --n 1024 --ckpt --out ctm.pt"""
import argparse, difflib, random, time, copy
import torch, torch.nn as nn, torch.nn.functional as F
from ctm import CTM, EOS, BOS, NONE

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("--words", default=None); ap.add_argument("--voice", default="d0", help="the one voice to train on (tag)")
ap.add_argument("--n", type=int, default=1024); ap.add_argument("--k_local", type=int, default=32); ap.add_argument("--g", type=float, default=1.1)
ap.add_argument("--S", type=int, default=4); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--ckpt", action="store_true")
ap.add_argument("--lr", type=float, default=1.5e-3); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--out", default="ctm.pt")
ap.add_argument("--hear_iters", type=int, default=600); ap.add_argument("--pred_w", type=float, default=1.0)
ap.add_argument("--talk_iters", type=int, default=400)
ap.add_argument("--chunk_pairs", type=int, default=24, help="new prompts per batch of data (reply stage)")
ap.add_argument("--u_chunk", type=int, default=40, help="new words/sentences per batch of data (understanding stage)")
ap.add_argument("--first_steps", type=int, default=80); ap.add_argument("--round_steps", type=int, default=40)
ap.add_argument("--max_rounds", type=int, default=5); ap.add_argument("--pass_rate", type=float, default=0.7); ap.add_argument("--pass_sim", type=float, default=0.85)
ap.add_argument("--u_final", type=int, default=300); ap.add_argument("--final_iters", type=int, default=800)
ap.add_argument("--fb_drop", type=float, default=0.5); ap.add_argument("--contrast", type=float, default=0.5); ap.add_argument("--margin", type=float, default=0.5)
ap.add_argument("--holdout_frac", type=float, default=0.15); ap.add_argument("--aug", action="store_true")
ap.add_argument("--no_sleep", action="store_true"); ap.add_argument("--sleep_every", type=int, default=2, help="in data batches")
ap.add_argument("--eval_n", type=int, default=40)
a = ap.parse_args()
torch.set_num_threads(a.threads)
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); random.seed(0)


def load_data(spec):
    """comma-separated .pt files; keeps only the chosen voice; pairs are matched by prompt text"""
    mels_, meta_, pid = [], [], {}
    for f in spec.split(","):
        dd = torch.load(f)
        for m, me in zip(dd["mels"], dd["meta"]):
            if me["tag"] != a.voice: continue
            me = dict(me); me["pair"] = pid.setdefault(me["prompt"], len(pid)); me["id"] = f"{len(meta_)}_{me['id']}"
            mels_.append(m); meta_.append(me)
    return mels_, meta_


mels_raw, meta = load_data(a.data)
n_sent = len(mels_raw)
if a.words:                                       # single spoken words (prompt = reply = the word)
    wm, wmeta = load_data(a.words)
    for k, (m, me) in enumerate(zip(wm, wmeta)):
        me["pair"] = 100000 + k; mels_raw.append(m); meta.append(me)
allm = torch.cat([m.float() for m in mels_raw])
st = dict(mean=allm.mean(0), std=allm.std(0) + 1e-3, floor=allm.min(0).values)
norm = lambda m: ((m.float() - st["mean"]) / st["std"])
mels = [norm(m) for m in mels_raw]
enc = lambda s: torch.tensor(list(s.encode("latin1")) + [EOS])
tgt_reply = [enc(m["reply"]) for m in meta]
tgt_prompt = [enc(m["prompt"]) for m in meta]
MODE = ["reply"]                                   # what it must say after listening: its 'reply', or what it 'prompt' (heard)
want = lambda i: meta[i]["reply" if MODE[0] == "reply" else "prompt"]

rr = random.Random(1)
sent_pairs = sorted({m["pair"] for m in meta[:n_sent]}); rr.shuffle(sent_pairs)
un_pairs = set(sent_pairs[: int(a.holdout_frac * len(sent_pairs))])         # sentences it never trains on
by_pair = {}
for i, m in enumerate(meta):
    if m["pair"] in un_pairs: continue
    by_pair.setdefault(m["pair"], []).append(i)
train_pairs = [p for p in by_pair if p < 100000]
word_pairs = [p for p in by_pair if p >= 100000]
unseen = [i for i, m in enumerate(meta[:n_sent]) if m["pair"] in un_pairs]
tr_all = [i for p in train_pairs for i in by_pair[p]]
pair_text = {m["pair"]: (m["prompt"], m["reply"]) for m in meta}
print(f"voice {a.voice}: {len(train_pairs)} train prompts, {len(word_pairs)} words, {len(unseen)} unseen prompts (never trained on); device {dev}")

model = CTM(n=a.n, n_mel=40, plastic=False, k_local=a.k_local, g=a.g).to(dev)
sil40 = (st["floor"] - st["mean"]) / st["std"]
model.silence.copy_(sil40)
model.ckpt = a.ckpt
cfg = dict(n=a.n, k_local=a.k_local, g=a.g, stack=1, S=a.S)
print("params", sum(p.numel() for p in model.parameters()), "edges", model.E)


def augment(x):
    T = x.shape[0]
    f = random.uniform(0.85, 1.15)
    x = F.interpolate(x.T[None], size=max(8, round(T * f)), mode="linear", align_corners=False)[0].T
    x = x + random.gauss(0, 0.3) + 0.1 * torch.randn_like(x)
    if random.random() < 0.5:
        w_ = random.randint(1, 4); b = random.randint(0, 40 - w_); x = x.clone(); x[:, b:b + w_] = sil40[b:b + w_]
    if random.random() < 0.5 and x.shape[0] > 30:
        w_ = random.randint(2, 10); b = random.randint(0, x.shape[0] - w_); x = x.clone(); x[b:b + w_] = sil40
    return x


def audio(ids, aug=False):
    xs = [augment(mels[i]) if aug else mels[i] for i in ids]
    Ta = max(len(x) for x in xs)
    return torch.stack([torch.cat([sil40.expand(Ta - len(x), -1), x]) for x in xs]).to(dev)       # left-pad with silence


def batch(ids, aug=False):
    M = audio(ids, aug)
    T = tgt_reply if MODE[0] == "reply" else tgt_prompt
    L = max(len(T[i]) for i in ids)
    Y = torch.stack([F.pad(T[i], (0, L - len(T[i])), value=-100) for i in ids])
    return M, Y.to(dev)


ema = [None]


def make_opt(lr, total):
    ema[0] = None
    o = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    return o, torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=max(total, 40), pct_start=0.1)


def step(opt, sched, loss):
    """one optimiser step with a spike guard: a loss far above its recent average is skipped, not learned from"""
    l = loss.item()
    if ema[0] is not None and l > 2.5 * ema[0] + 1.0:
        opt.zero_grad(); sched.step(); return False
    ema[0] = l if ema[0] is None else 0.98 * ema[0] + 0.02 * l
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); return True


# ------------------------------------------------------------------ stage 1: hear (sound only)
def hear_stage():
    if a.hear_iters <= 0: return
    ids_all = [i for i in range(len(mels)) if meta[i]["pair"] not in un_pairs]
    opt, sched = make_opt(a.lr, a.hear_iters)
    model.want_pred = True
    t0 = time.time(); run = [0.0, 0]
    for it in range(1, a.hear_iters + 1):
        M = audio(random.sample(ids_all, min(a.bs, len(ids_all))), aug=a.aug)
        v, pred = model.encode(M)
        k_ = model.pred_k
        loss = a.pred_w * F.mse_loss(pred[:, :-k_], M[:, k_:])           # anticipate the sound
        step(opt, sched, loss)
        run[0] += loss.item(); run[1] += 1
        if it % 50 == 0:
            print(f"[hear] it {it:5d} predict-sound mse {run[0]/run[1]:.3f}  [{time.time()-t0:.0f}s]", flush=True); run = [0.0, 0]
    model.want_pred = False


# ------------------------------------------------------------------ stage 3: talk (text only, sound is silence)
def talk_stage():
    if a.talk_iters <= 0: return
    texts = [pair_text[p][1] for p in train_pairs] + [pair_text[p][0] for p in train_pairs]
    opt, sched = make_opt(a.lr, a.talk_iters)
    t0 = time.time(); run = [0.0, 0.0, 0]
    for it in range(1, a.talk_iters + 1):
        bt = random.sample(texts, min(a.bs, len(texts)))
        Y = [enc(t) for t in bt]
        L = max(len(y) for y in Y)
        Y = torch.stack([F.pad(y, (0, L - len(y)), value=-100) for y in Y]).to(dev)
        M = sil40.expand(len(bt), 8, -1).contiguous().to(dev)
        logits = model(M, Y, S=a.S)
        loss = F.cross_entropy(logits.reshape(-1, 256), Y.reshape(-1), ignore_index=-100)
        step(opt, sched, loss)
        m = Y != -100
        run[0] += loss.item(); run[1] += (logits.argmax(-1)[m] == Y[m]).float().mean().item(); run[2] += 1
        if it % 50 == 0:
            print(f"[talk] it {it:5d} loss {run[0]/run[2]:.3f} char-acc {run[1]/run[2]:.2f}  [{time.time()-t0:.0f}s]", flush=True); run = [0.0, 0.0, 0]


# ------------------------------------------------------------------ stages 2 and 4: learn from data in batches, with tests
def say_loss(ids, blind_frac=0.0, with_contrast=False):
    M, Y = batch(ids, aug=a.aug)
    blind = (torch.rand(len(ids), device=dev) < blind_frac) if blind_frac > 0 else None
    logits = model(M, Y, S=a.S, blind=blind)
    ce = F.cross_entropy(logits.reshape(-1, 256), Y.reshape(-1), ignore_index=-100, reduction="none").view(Y.shape)
    vm = (Y != -100).float()
    loss = (ce * vm).sum() / vm.sum()
    if with_contrast and a.contrast > 0 and len(ids) >= 4:       # the same words must be LESS likely after someone else's sound
        k = min(16, len(ids)); sub = torch.arange(k, device=dev)
        ls = model(M[sub].roll(1, 0), Y[sub], S=a.S, blind=None if blind is None else blind[sub])
        ce_s = F.cross_entropy(ls.reshape(-1, 256), Y[sub].reshape(-1), ignore_index=-100, reduction="none").view(k, -1)
        per = lambda c_: (c_ * vm[sub]).sum(1) / vm[sub].sum(1)
        diff = (Y[sub].roll(1, 0) != Y[sub]).any(1).float()
        closs = (torch.relu(a.margin - (per(ce_s) - per(ce[sub]))) * diff).sum() / diff.sum().clamp(min=1)
        loss = loss + a.contrast * closs
    m = Y != -100
    return loss, (logits.argmax(-1)[m] == Y[m]).float().mean().item()


@torch.no_grad()
def listening_gap(ids):
    """does what is said depend on what was heard?  loss with the right sound vs somebody else's sound"""
    model.eval()
    M, Y = batch(ids[:16])
    def lo(Mx):
        return F.cross_entropy(model(Mx, Y, S=a.S).reshape(-1, 256), Y.reshape(-1), ignore_index=-100).item()
    r, o = lo(M), lo(M.roll(1, 0))
    model.train()
    return r, o


@torch.no_grad()
def generate_for(i):
    return model.generate(audio([i]), S=a.S)


@torch.no_grad()
def probe(pairs):
    """free-running test: speak, then compare to the wanted text. returns {pair: (similarity, output)}"""
    model.eval(); out = {}
    for p in pairs:
        i = random.choice(by_pair[p])
        o = generate_for(i)
        out[p] = (difflib.SequenceMatcher(None, o, want(i)).ratio(), o)
    model.train()
    return out


neighbours = {}
def similar(p, pool, k=3):
    key = (MODE[0], p)
    if key not in neighbours:
        txt = lambda q: pair_text[q][0] + " | " + pair_text[q][1]
        sc = sorted(((difflib.SequenceMatcher(None, txt(p), txt(q)).ratio(), q) for q in pool if q != p), reverse=True)
        neighbours[key] = [q for _, q in sc[:k]]
    return neighbours[key]


def exact(ids):
    model.eval(); ok = 0; shown = []
    ids = ids[:: max(1, len(ids) // a.eval_n)][: a.eval_n]
    for i in ids:
        o = generate_for(i); ok += o == want(i)
        if len(shown) < 3: shown.append((meta[i]["prompt"], want(i), o))
    model.train()
    return ok / max(1, len(ids)), shown


def report(groups):
    res = {}
    for name, ids_ in groups:
        if not ids_: continue
        acc, shown = exact(ids_); res[name] = acc
        print(f"   {name} exact: {acc:.2f}   e.g. " + " | ".join(f"{q!r}->{o!r} (want {w!r})" for q, w, o in shown[:2]), flush=True)
    r, o = listening_gap(tr_all[:: max(1, len(tr_all) // 16)])
    print(f"   listening: loss with the right sound {r:.2f}, with another sound {o:.2f}  (gap {o - r:+.2f})", flush=True)
    return res


def save(path):
    torch.save(dict(model=model.state_dict(), stats=st, cfg=cfg), path)


def sleep_gated(opt, probe_ids):
    """downtime: neurons drift, weak synapses are replaced - kept only if a test shows nothing got worse"""
    model.eval()
    with torch.no_grad():
        M, Y = batch(probe_ids)
        base = F.cross_entropy(model(M, Y, S=a.S).reshape(-1, 256), Y.reshape(-1), ignore_index=-100).item()
    snap = copy.deepcopy(model.state_dict())
    model.track_corr = True
    with torch.no_grad(): model(M, Y, S=a.S)
    model.track_corr = False
    rho = model.move_neurons()
    info = model.sleep(rho=rho, rewire_frac=0.02)
    ch = info.pop("changed")
    with torch.no_grad():
        after = F.cross_entropy(model(M, Y, S=a.S).reshape(-1, 256), Y.reshape(-1), ignore_index=-100).item()
    model.train()
    if after > base * 1.05 + 0.02:
        model.load_state_dict(snap); print(f"   sleep REVERTED (test loss {base:.3f} -> {after:.3f})", flush=True); return False
    if ch is not None and model.W in opt.state:
        for k in ("exp_avg", "exp_avg_sq"): opt.state[model.W][k][ch] = 0
    print(f"   sleep kept (test loss {base:.3f} -> {after:.3f}); " + ", ".join(f"{k}={v:.3g}" for k, v in info.items()), flush=True)
    return True


def learn_stage(tag, pairs, chunk_pairs, final_iters, groups, best_path=None):
    """introduce `pairs` in order of length, a small batch at a time: train, test, give feedback on failures, quiz on the old"""
    order = sorted(pairs, key=lambda p: (p < 100000, sum(len(mels[i]) for i in by_pair[p]) / len(by_pair[p])))   # words first, then by length
    chunks = [order[i:i + chunk_pairs] for i in range(0, len(order), chunk_pairs)]
    est = len(chunks) * (a.first_steps + 2 * a.round_steps) + final_iters
    opt, sched = make_opt(a.lr, est * 3)                 # lr stays high through the batches and anneals in the final phase
    mastered, hard = [], {}
    t0 = time.time(); best = -1.0

    def train(steps, pool_new, remedial):
        run = [0.0, 0.0, 0]
        for _ in range(steps):
            n_new = max(2, a.bs // 2)
            ps = random.choices(pool_new + remedial * 2, k=n_new)
            if mastered:                                   # remembering: replay earlier material, hard items more often
                ps += random.choices(mastered, weights=[3.0 if p in hard else 1.0 for p in mastered], k=a.bs - len(ps))
            loss, acc = say_loss([random.choice(by_pair[p]) for p in ps], a.fb_drop, True)
            step(opt, sched, loss)
            run[0] += loss.item(); run[1] += acc; run[2] += 1
        return run[0] / max(1, run[2]), run[1] / max(1, run[2])

    for ci, chunk in enumerate(chunks):
        rem = []
        for rounds in range(a.max_rounds):
            lo, ac = train(a.first_steps if rounds == 0 else a.round_steps, chunk, rem)
            test_pairs = chunk + random.sample(mastered, min(12, len(mastered)))        # the new batch + a surprise quiz on the old
            res = probe(test_pairs)
            fails = [p for p, (s, _) in res.items() if s < a.pass_sim]
            new_pass = sum(res[p][0] >= a.pass_sim for p in chunk) / len(chunk)
            for p in test_pairs:
                if res[p][0] >= a.pass_sim: hard.pop(p, None)
                else: hard[p] = 1
            print(f"[{tag}] batch {ci+1}/{len(chunks)} round {rounds+1}: loss {lo:.3f} char-acc {ac:.2f}  passed {new_pass:.0%} of the new batch, "
                  f"{len(fails)} fails in {len(test_pairs)} tests  [{time.time()-t0:.0f}s]", flush=True)
            if new_pass >= a.pass_rate and not [p for p in fails if p in mastered]: break
            rem = list(dict.fromkeys(fails + [q for p in fails for q in similar(p, pairs)]))     # feedback: failed items + similar ones
        mastered += chunk
        if not a.no_sleep and (ci + 1) % a.sleep_every == 0:
            sleep_gated(opt, [random.choice(by_pair[p]) for p in random.sample(mastered, min(24, len(mastered)))])
        if (ci + 1) % 4 == 0 or ci == len(chunks) - 1:
            rep = report(groups)
            if best_path and rep.get("train", 0) >= best: best = rep.get("train", 0); save(best_path)
    print(f"[{tag}] final consolidation on all {len(mastered)}", flush=True)
    opt2, sched2 = make_opt(a.lr / 2, final_iters)
    for k in range(1, final_iters + 1):
        ps = random.choices(mastered, weights=[3.0 if p in hard else 1.0 for p in mastered], k=a.bs)
        loss, acc = say_loss([random.choice(by_pair[p]) for p in ps], a.fb_drop, True)
        step(opt2, sched2, loss)
        if k % 100 == 0:
            print(f"[{tag} final] it {k} loss {loss.item():.3f} char-acc {acc:.2f}  [{time.time()-t0:.0f}s]", flush=True)
        if k % 400 == 0 or k == final_iters:
            rep = report(groups)
            if best_path and rep.get("train", 0) >= best: best = rep.get("train", 0); save(best_path)


t0 = time.time()
print("=== stage 1: HEAR (sound only) ===", flush=True); hear_stage()
print("=== stage 2: UNDERSTAND (say back what was heard: words, then sentences) ===", flush=True)
MODE[0] = "prompt"
words_ids = [i for p in word_pairs for i in by_pair[p]]
sent_ids = [i for p in train_pairs for i in by_pair[p]]
learn_stage("understand", word_pairs + train_pairs, a.u_chunk, a.u_final,
            [("train-words", words_ids), ("train", sent_ids), ("UNSEEN-sentences-restated", unseen)])
save(a.out + ".stage2")
print("=== stage 3: TALK (text only) ===", flush=True); talk_stage(); save(a.out + ".stage3")
print("=== stage 4: LEARN to answer, in batches with tests ===", flush=True)
MODE[0] = "reply"
learn_stage("learn", train_pairs, a.chunk_pairs, a.final_iters, [("train", tr_all), ("UNSEEN-PROMPTS", unseen)], best_path=a.out + ".best")
save(a.out)
print(f"done in {time.time()-t0:.0f}s", flush=True)
