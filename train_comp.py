"""Comprehension-first training for the CTM (single voice), with a hard wall-clock budget and early stop.
  A. UNDERSTAND (training-only probe): learn to recognise speech WHILE listening (streaming CTC letters on words + sentences).
  B. LEARN TO ANSWER: reply training (efference-copy feedback, partly blinded) with the comprehension signal kept ON,
     so learning to talk cannot push the listening out again.  Failures are replayed (mastery loop); unseen prompts are the test.
   python train_comp.py data_sapi4.pt --words words_sapi4.pt --n 512 --max_minutes 85 --out ctm.pt"""
import argparse, random, re, time, difflib, torch, torch.nn.functional as F
from ctm import CTM, BOS, NONE
import grid

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("--words"); ap.add_argument("--voice", default="d0")
ap.add_argument("--n", type=int, default=512); ap.add_argument("--k_local", type=int, default=16); ap.add_argument("--g", type=float, default=1.1)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--tail", type=int, default=40); ap.add_argument("--hold", type=float, default=0.15); ap.add_argument("--S", type=int, default=4)
ap.add_argument("--max_minutes", type=float, default=85); ap.add_argument("--a_frac", type=float, default=0.6, help="share of the time budget for stage A")
ap.add_argument("--check_after", type=float, default=0.35, help="fraction of stage A after which unseen similarity must exceed --min_sim, else stop")
ap.add_argument("--min_sim", type=float, default=0.15)
ap.add_argument("--ctc_w", type=float, default=0.5, help="comprehension weight kept on during reply training")
ap.add_argument("--fb_drop", type=float, default=0.5); ap.add_argument("--eval_every", type=int, default=250)
ap.add_argument("--init", default=None); ap.add_argument("--out", default="ctm.pt"); ap.add_argument("--ckpt", action="store_true")
ap.add_argument("--target", default="reply", choices=["reply", "prompt"], help="prompt = say back what was heard (bridge from hearing to talking)"); ap.add_argument("--mem", action="store_true", help="episodic memory: the reply can look back over what was heard"); ap.add_argument("--aug", action="store_true"); ap.add_argument("--word_frac", type=float, default=0.3); ap.add_argument("--no_b", action="store_true"); ap.add_argument("--inner", action="store_true", help="inner speech: read the recognised text back before answering"); ap.add_argument("--noise", type=float, default=0.06); ap.add_argument("--copy", action="store_true", help="pointer-copy from the read-back text"); ap.add_argument("--text_seeds", type=int, default=0, help="extra TEXT-only prompts (no audio) from this many generator seeds"); ap.add_argument("--text_frac", type=float, default=0.5); ap.add_argument("--text_bs", type=int, default=0); ap.add_argument("--n_in", type=int, default=48); ap.add_argument("--n_fb", type=int, default=16); ap.add_argument("--n_out", type=int, default=64); ap.add_argument("--patience", type=int, default=0, help="stop (keeping the best) after this many checkpoints without a real gain in unseen-prompt answer quality"); ap.add_argument("--min_gain", type=float, default=0.01); ap.add_argument("--sched", type=float, default=0.0, help="scheduled sampling: share of previous letters taken from the network's own guesses"); ap.add_argument("--prewire", action="store_true"); ap.add_argument("--text_seed0", type=int, default=0); ap.add_argument("--prev_noise", type=float, default=0.0); ap.add_argument("--pool_mod", default="chat_synth5"); ap.add_argument("--curriculum", action="store_true", help="spend text training on the skills not yet mastered"); ap.add_argument("--cur_every", type=int, default=30); ap.add_argument("--text_noise", type=float, default=0.0); ap.add_argument("--keep_hearing", type=int, default=0, help="extra listening (CTC) batch of this size with every text step, so hearing is not forgotten"); ap.add_argument("--focal", type=float, default=0.0, help="down-weight letters already predicted well (hard-letter focus)"); ap.add_argument("--text_tail", action="store_true", help="text-only practice also gets the silent listening tail that real use has before reading starts"); ap.add_argument("--core", default="ctm", choices=["ctm", "ca"]); ap.add_argument("--ca_g", type=int, default=12); ap.add_argument("--ca_c", type=int, default=8); ap.add_argument("--ca_hex", action="store_true"); ap.add_argument("--code_p", type=float, default=0.0, help="share of samples whose read-back carries a 16-bit code per word on the 16 extra inputs (grid.codes_for)"); ap.add_argument("--vis_p", type=float, default=0.0, help="share of practice prompts shown with their 16x16 dot picture (grid.py), streamed row by row"); ap.add_argument("--left_pad", action="store_true", help="pad short utterances with silence before them, not after"); ap.add_argument("--think", type=int, default=0, help="silent thinking steps between reading the question and answering"); ap.add_argument("--num_w", type=float, default=0.0, help="arithmetic as a skill of its own: weight of a loss that makes the state after reading the question hold the numeric result (no talking)"); ap.add_argument("--skill_hold", type=int, default=6, help="1 in this many arithmetic operand combinations is never trained on (skill test)"); ap.add_argument("--echo", action="store_true", help="reply = the question as heard, then = , then the answer (think out loud)")
a = ap.parse_args()
T0 = time.time()
torch.manual_seed(0); random.seed(0); torch.set_num_threads(a.threads)
dev = "cuda" if torch.cuda.is_available() else "cpu"
BLANK = 256
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower().replace("-", " "))).strip()
left = lambda: a.max_minutes * 60 - (time.time() - T0)

items = []                                     # dict(mel, say(text heard), reply, kind, pair)
stats = None
for path, kind in [(a.data, "sent"), (a.words, "word")]:
    if not path: continue
    d = torch.load(path); stats = stats or d["stats"]
    for m, me in zip(d["mels"], d["meta"]):
        if me["tag"] in a.voice.split(","): items.append(dict(mel=m, say=clean(me["prompt"]), reply=me["reply"], prompt=me["prompt"], kind=kind, pair=(kind, me["reply"] if kind == "sent" else me["pair"])))
if a.target == "prompt":
    for it in items: it["reply"] = it["prompt"]
if a.echo:
    for it in items:
        if it['kind'] == 'sent': it['reply'] = it['say'] + ' = ' + it['reply']
mean, std = stats["mean"], stats["std"]
sil = (stats["floor"] - mean) / std
sent_pairs = sorted({it["pair"] for it in items if it["kind"] == "sent"}); random.Random(1).shuffle(sent_pairs)
unseen = set(sent_pairs[: int(len(sent_pairs) * a.hold)])
train = [i for i, it in enumerate(items) if it["pair"] not in unseen]
test_un = [i for i, it in enumerate(items) if it["pair"] in unseen]
train_w = [i for i in train if items[i]["kind"] == "word"]; train_s = [i for i in train if items[i]["kind"] == "sent"]
print(f"{len(train_s)} train sentences, {len(train_w)} words, {len(test_un)} unseen; device {dev}; budget {a.max_minutes} min", flush=True)

if a.core == 'ca':
    from ca import CAInner
    model = CAInner(G=a.ca_g, C=a.ca_c, hex=a.ca_hex, think=a.think).to(dev)
else:
    model = CTM(n=a.n, k_local=a.k_local, g=a.g, plastic=False, n_in=a.n_in, n_fb=a.n_fb, n_out=a.n_out).to(dev)
if a.init: print("init", model.load_state_dict(torch.load(a.init, map_location=dev)["model"], strict=False))
if a.prewire: model.prewire_copy(); print("copy pointer pre-wired", flush=True)
model.silence.copy_(sil); model.ckpt = a.ckpt; model.want_ctc = True; model.use_mem = a.mem; model.vocab_list = sorted({w for it in items if it['kind'] == 'word' for w in it['say'].split()}); model.vocab = set(model.vocab_list); model.use_inner = a.inner; model.use_copy = a.copy; model.echo = a.echo; model.think = a.think
print("params", sum(p.numel() for p in model.parameters()), flush=True)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)


def norm(i): return (items[i]["mel"].float() - mean) / std


def audio(ids, aug=False):
    ms = [norm(i) for i in ids]
    if aug: ms = [m * (1 + 0.1 * torch.randn(1)) + 0.1 * torch.randn(1) for m in ms]
    Ta = max(len(m) for m in ms)
    M = sil.expand(len(ms), Ta, -1).clone()
    if a.left_pad:                                                     # silence BEFORE the speech: the gap from the end of the question to the answer is then the same as in real use
        for k, m in enumerate(ms): M[k, Ta - len(m):] = m
        return M.to(dev), torch.full((len(ms),), Ta)
    for k, m in enumerate(ms): M[k, : len(m)] = m
    return M.to(dev), torch.tensor([len(m) for m in ms])


def ctc_of(lens, Y_say, S_out=None):
    lp = F.log_softmax(model.ctc, -1).transpose(0, 1)
    il = torch.clamp(lens + a.tail, max=model.ctc.shape[1])
    return F.ctc_loss(lp, torch.cat(Y_say), il, torch.tensor([len(y) for y in Y_say]), blank=BLANK, zero_infinity=True)


def say_targets(ids): return [torch.tensor(list(items[i]["say"].encode("latin1"))) for i in ids]


def listen_loss(ids, aug=False):                                         # stage A: only listen, only comprehension
    M, lens = audio(ids, aug)
    M = torch.cat([M, sil.expand(len(ids), a.tail, -1).to(dev)], 1)
    model.encode(M)
    return ctc_of(lens, say_targets(ids))


def reply_targets(ids):
    Y = [torch.tensor(list(items[i]["reply"].encode("latin1")) + [0]) for i in ids]
    L = max(len(y) for y in Y)
    return torch.stack([F.pad(y, (0, L - len(y)), value=-100) for y in Y]).to(dev)


END = lambda: ([32, 61] if a.echo else [])      # end-of-question marker ' =' read after the heard text (the copy pointer then also copies it: 'finished the question')


def inner_text(ids, noisy=False):
    ys = []
    for i in ids:
        b = list(items[i]["say"].encode("latin1"))
        if noisy:                                                  # imitate the listener's own slips: dropped / wrong letters
            b = [c if random.random() > a.noise else (random.choice(b) if random.random() < 0.3 else -1) for c in b]
            b = [c for c in b if c >= 0]
        ys.append(torch.tensor(b[: model.inner_max - 2] + END() if b else [32] + END()))
    L = max(len(y) for y in ys)
    return torch.stack([F.pad(y, (0, L - len(y)), value=-100) for y in ys]).to(dev)


text_pool, pool_kind, kinds, by_kind, k_acc = [], [], [], {}, {}
NUMOF, skill_test, ARITH = {}, [], {'sum2', 'minus', 'sum3', 'double', 'onemore', 'after'}
import zlib
from chat_synth2 import NUM as _NUM
_NUMI = {w_: i_ for i_, w_ in enumerate(_NUM)}
if a.inner and a.text_seeds:
    import importlib; pool_mod = importlib.import_module(a.pool_mod)
    heldout = {clean(items[i]["prompt"]) for i in test_un}
    try:
        heldout |= {clean(q) for _, q, _ in torch.load("exam.pt")["items"]}
    except Exception: pass
    seen = set()
    for sd in range(a.text_seed0 + 1, a.text_seed0 + a.text_seeds + 1):
        trip = pool_mod.gen(sd) if hasattr(pool_mod, "gen") else [("x", q, r_) for q, r_ in pool_mod.synth_pairs(seed=sd)]
        for k_, q, r_ in trip:
            c = clean(q)
            if c in heldout or q in seen: continue
            if k_ in ARITH and a.num_w > 0:
                tw = re.findall(r"[a-z]+", r_.lower()); nv = _NUMI.get(tw[-1], -100) if tw else -100
                if nv >= 0 and zlib.crc32(r_.split('.')[0].encode()) % a.skill_hold == 0: skill_test.append((c, nv)); seen.add(q); continue   # operand combination kept for the skill test
                NUMOF[c] = nv
            seen.add(q); text_pool.append((c, (c + ' = ' + r_) if a.echo else r_)); pool_kind.append(k_)
    kinds = sorted(set(pool_kind)); by_kind = {k_: [i for i, kk in enumerate(pool_kind) if kk == k_] for k_ in kinds}
    k_acc = {k_: 0.0 for k_ in kinds}
    print(f"text-only pool: {len(text_pool)} prompts (held out {len(heldout)}); arithmetic skill test items {len(skill_test)}", flush=True)


def pick_batch(n):
    if not (a.curriculum and kinds): return random.sample(text_pool, n)
    w = [0.05 + (1.0 - k_acc[k_]) ** 2 for k_ in kinds]                 # unmastered skills get most of the practice, mastered ones a trickle (so they are not forgotten)
    chosen = random.choices(kinds, weights=w, k=n)
    return [text_pool[random.choice(by_kind[k_])] for k_ in chosen]


def tf_accuracy(per=10):
    """Per skill: share of replies reproduced exactly when each letter is predicted from the true previous letters (cheap mastery test)."""
    model.eval(); res = {}
    with torch.no_grad():
        for k_ in kinds:
            batch = [text_pool[i] for i in random.sample(by_kind[k_], min(per, len(by_kind[k_])))]
            Y = torch.stack([F.pad(torch.tensor(list(r_.encode("latin1")) + [0]), (0, 300), value=-100)[:300] for _, r_ in batch])
            L = int(max(len(r_) + 1 for _, r_ in batch)); Y = Y[:, :L].to(dev)
            ys = [torch.tensor(list(c.encode("latin1"))[: model.inner_max - 2] + END()) for c, _ in batch]
            Li = max(len(y) for y in ys); inner = torch.stack([F.pad(y, (0, Li - len(y)), value=-100) for y in ys]).to(dev)
            was = model.want_ctc; model.want_ctc = False
            lg = model(sil.expand(len(batch), 1, -1).to(dev), Y, S=a.S, inner=inner, tail=(model.ctc_tail if a.text_tail else 0))
            model.want_ctc = was
            ok = (lg.argmax(-1) == Y); valid = Y >= 0
            res[k_] = 0.5 * ((ok | ~valid).all(1).float().mean().item()) + 0.5 * ((ok & valid).sum().item() / valid.sum().item())
    model.train()
    return res


num_log = [0.0]


def text_loss(n):
    """Reading + answering trained from typed text only (no audio): a language-area exercise with far more variety than we can speak."""
    batch = pick_batch(n)
    if a.target == "prompt": batch = [(c, c) for c, _ in batch]
    Y = torch.stack([F.pad(torch.tensor(list(r_.encode("latin1")) + [0]), (0, 300), value=-100)[:300] for _, r_ in batch])
    L = int(max(len(r_) + 1 for _, r_ in batch)); Y = Y[:, :L].to(dev)
    ys = []
    for c, _ in batch:
        b = [x for x in c.encode("latin1") if random.random() >= a.text_noise] or [32]
        ys.append(torch.tensor(b[: model.inner_max - 2] + END()))
    Li = max(len(y) for y in ys); inner = torch.stack([F.pad(y, (0, Li - len(y)), value=-100) for y in ys]).to(dev)
    blind = (torch.rand(n) < a.fb_drop).to(dev)
    M = sil.expand(n, 1, -1).to(dev)
    was = model.want_ctc; model.want_ctc = False
    prev_tokens = None
    if a.sched > 0:
        with torch.no_grad():
            pred = model(M, Y, S=a.S, blind=blind, inner=inner, tail=(model.ctc_tail if a.text_tail else 0)).argmax(-1)
        take = torch.rand(Y.shape, device=Y.device) < a.sched
        prev_tokens = torch.cat([torch.full((Y.shape[0], 1), 256, device=Y.device, dtype=Y.dtype), torch.where(take[:, :-1], pred[:, :-1], Y[:, :-1])], 1)
    vis = grid.batch([c for c, _ in batch], a.vis_p).to(dev) if a.vis_p > 0 else None
    logits = model(M, Y, S=a.S, blind=blind, inner=inner, tail=(model.ctc_tail if a.text_tail else 0), prev_noise=a.prev_noise, prev_tokens=prev_tokens, vis=vis, wcode=grid.codes_for(inner.cpu(), a.code_p).to(dev) if a.code_p > 0 else None)
    model.want_ctc = was
    numl = 0.0
    if a.num_w > 0:
        tg = torch.tensor([NUMOF.get(c, -100) for c, _ in batch], device=dev)
        if (tg >= 0).any():
            nl = F.cross_entropy(model.num_head(model.skill_state), tg, ignore_index=-100); numl = a.num_w * nl; num_log[0] = nl.item()
    if a.focal > 0:
        ce = F.cross_entropy(logits.reshape(-1, 256), Y.reshape(-1), ignore_index=-100, reduction="none")
        valid = (Y.reshape(-1) >= 0).float()
        w = (1 - torch.exp(-ce.detach())) ** a.focal
        return (w * ce).sum() / valid.sum().clamp(min=1) * 4.0 + numl
    return F.cross_entropy(logits.reshape(-1, 256), Y.reshape(-1), ignore_index=-100) + numl


def answer_loss(ids, aug=False):                                         # stage B: reply (CE) + comprehension kept on
    M, lens = audio(ids, aug)
    Y = reply_targets(ids)
    blind = (torch.rand(len(ids)) < a.fb_drop).to(dev)
    vis = grid.batch([items[i]['say'] for i in ids], a.vis_p).to(dev) if a.vis_p > 0 else None
    inn = inner_text(ids, noisy=True) if a.inner else None
    logits = model(M, Y, S=a.S, blind=blind, inner=inn, prev_noise=a.prev_noise, vis=vis, wcode=grid.codes_for(inn.cpu(), a.code_p).to(dev) if (a.code_p > 0 and inn is not None) else None)
    ce = F.cross_entropy(logits.reshape(-1, 256), Y.reshape(-1), ignore_index=-100)
    cc = ctc_of(lens, say_targets(ids))
    return ce + a.ctc_w * cc, ce.item(), cc.item()


@torch.no_grad()
def decode_say(ids):
    M, lens = audio(ids)
    M = torch.cat([M, sil.expand(len(ids), a.tail, -1).to(dev)], 1)
    model.encode(M)
    best = model.ctc.argmax(-1).cpu(); out = []
    for b in range(len(ids)):
        s, prev = [], BLANK
        for t in range(int(lens[b]) + a.tail):
            c = int(best[b, t])
            if c != prev and c != BLANK: s.append(c)
            prev = c
        out.append(bytes(s).decode("latin1"))
    return out


def eval_understand(name, ids, n=40):
    ids = random.Random(5).sample(ids, min(n, len(ids)))
    hyp = decode_say(ids)
    ex = sum(h == items[i]["say"] for i, h in zip(ids, hyp)) / len(ids)
    sim = sum(difflib.SequenceMatcher(None, h, items[i]["say"]).ratio() for i, h in zip(ids, hyp)) / len(ids)
    print(f"   hear {name:7s} exact {ex:.2f} sim {sim:.2f}   e.g. " + " | ".join(f"'{items[i]['say']}' -> '{asc(h)}'" for i, h in list(zip(ids, hyp))[:2]), flush=True)
    return sim


@torch.no_grad()
def eval_reply(name, ids, n=24):
    ids = random.Random(7).sample(ids, min(n, len(ids)))
    model.want_ctc = False; ex = sim = 0; shown = []; fails = []
    for i in ids:
        M = ((items[i]["mel"].float() - mean) / std)[None].to(dev)
        h = model.generate(M, max_len=len(items[i]["reply"]) + 8, S=a.S)
        ok = h == items[i]["reply"]; ex += ok; sim += difflib.SequenceMatcher(None, h, items[i]["reply"]).ratio()
        if not ok: fails.append(i)
        if len(shown) < 2: shown.append(f"'{items[i]['prompt']}' -> '{asc(h)}' (want '{items[i]['reply']}')")
    model.want_ctc = True
    print(f"   reply {name:9s} exact {ex/len(ids):.2f} sim {sim/len(ids):.2f}   e.g. " + " | ".join(shown), flush=True)
    return sim / len(ids), fails


@torch.no_grad()
def reply_gap(ids, n=16):
    ids = random.Random(8).sample(ids, min(n, len(ids))); other = ids[5 % len(ids):] + ids[: 5 % len(ids)]
    M, _ = audio(ids); Mo, _ = audio(other); Y = reply_targets(ids)
    model.want_ctc = False
    r = F.cross_entropy(model(M, Y, S=a.S, inner=inner_text(ids) if a.inner else None).reshape(-1, 256), Y.reshape(-1), ignore_index=-100).item()
    o = F.cross_entropy(model(Mo, Y, S=a.S, inner=inner_text(other) if a.inner else None).reshape(-1, 256), Y.reshape(-1), ignore_index=-100).item()
    model.want_ctc = True
    return r, o


asc = lambda t: "".join(c if 32 <= ord(c) < 127 else "?" for c in t)


def save(path):
    torch.save(dict(model=model.state_dict(), stats=stats, cfg=dict(n=a.n, k_local=a.k_local, g=a.g, stack=1, S=a.S, mem=a.mem, inner=a.inner, copy=a.copy, echo=a.echo, think=a.think, core=a.core, ca_g=a.ca_g, ca_c=a.ca_c, ca_hex=a.ca_hex, n_in=a.n_in, n_fb=a.n_fb, n_out=a.n_out)), path)


def run_stage(name, budget, make_loss, evaluate):
    t_end = time.time() + budget; t_start = time.time(); it = 0; ema = None; run = []
    while time.time() < t_end and left() > 30:
        it += 1
        frac = (time.time() - t_start) / budget
        for g in opt.param_groups: g["lr"] = a.lr * min(1.0, it / 50) * (0.05 + 0.95 * 0.5 * (1 + torch.cos(torch.tensor(frac * 3.14159)).item()))
        model.train()
        loss, info = make_loss()
        if ema is not None and loss.item() > 2.5 * ema + 1: opt.zero_grad(); continue      # spike guard
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        ema = loss.item() if ema is None else 0.95 * ema + 0.05 * loss.item(); run.append(loss.item())
        if it % 25 == 0:
            print(f"[{name}] it {it:5d} loss {sum(run)/len(run):.3f} {info}  [{(time.time()-T0)/60:.1f} min]", flush=True); run = []
        if it % a.eval_every == 0:
            model.eval(); stop = evaluate(it, frac)
            if stop: print(f"[{name}] early stop: {stop}", flush=True); return False
    model.eval(); evaluate(it, 1.0, final=True)
    return True


# ------------------------------------------------------------------ stage A
def make_A():
    nw = int(a.bs * a.word_frac) if train_w else 0
    ids = random.sample(train_w, nw) + random.sample(train_s, a.bs - nw)
    return listen_loss(ids, a.aug), ""


def eval_A(it, frac, final=False):
    eval_understand("words", train_w); eval_understand("train", train_s); sim = eval_understand("UNSEEN", test_un)
    save(a.out + ".stageA")
    if not final and frac >= a.check_after and sim < a.min_sim: return f"unseen-sentence similarity {sim:.2f} < {a.min_sim} after {frac:.0%} of stage A"
    return None


print("=== A: UNDERSTAND (recognise speech while listening) ===", flush=True)
ok = run_stage("A", a.max_minutes * 60 * a.a_frac, make_A, eval_A)
if not ok or a.no_b:
    print("stopped before stage B"); save(a.out); raise SystemExit(0)

# ------------------------------------------------------------------ stage B
fails_all, best, bad = set(), -1, 0
text_its = 0
for g in opt.param_groups: g["initial_lr"] = a.lr


def make_B():
    pool = random.sample(train_s, a.bs // 2) + [i for i in random.sample(sorted(fails_all), min(len(fails_all), a.bs // 2))]
    pool += random.sample(train_s, a.bs - len(pool))
    if text_pool and random.random() < a.text_frac:
        global text_its
        text_its += 1
        if a.curriculum and text_its % a.cur_every == 1:
            acc = tf_accuracy()
            for k_ in kinds: k_acc[k_] = acc[k_] if text_its == 1 else 0.5 * k_acc[k_] + 0.5 * acc[k_]
            print("   mastery (half exact-reply, half per-letter): " + " ".join(f"{k_}={k_acc[k_]:.2f}" for k_ in kinds), flush=True)
        ce = text_loss(a.text_bs or a.bs)
        if a.keep_hearing:
            nw = int(a.keep_hearing * a.word_frac) if train_w else 0
            hl = listen_loss(random.sample(train_w, nw) + random.sample(train_s, a.keep_hearing - nw), a.aug)
            return ce + a.ctc_w * hl, f"TEXT reply-ce {ce.item():.2f} hear-ctc {hl.item():.2f}" + (f" num-ce {num_log[0]:.2f}" if a.num_w > 0 else "")
        return ce, f"TEXT reply-ce {ce.item():.2f}"
    loss, ce, cc = answer_loss(pool[: a.bs], a.aug)
    return loss, f"reply-ce {ce:.2f} ctc {cc:.2f}"


@torch.no_grad()
def skill_eval():
    """Arithmetic as its own skill: does the state after reading the question hold the right number?  On combinations never trained vs. trained."""
    if not (a.num_w > 0 and skill_test): return
    model.eval(); res = {}
    trained = [(c, NUMOF[c]) for c in random.sample(sorted(NUMOF), min(300, len(NUMOF))) if NUMOF[c] >= 0]
    for name, items in (("HELD-OUT combos", skill_test[:300]), ("trained combos", trained)):
        ok = 0
        for i in range(0, len(items), 100):
            ch = items[i:i + 100]
            ys = [torch.tensor(list(c.encode("latin1"))[: model.inner_max - 2] + END()) for c, _ in ch]
            Li = max(len(y) for y in ys); inner = torch.stack([F.pad(y, (0, Li - len(y)), value=-100) for y in ys]).to(dev)
            was = model.want_ctc; model.want_ctc = False
            model(sil.expand(len(ch), 1, -1).to(dev), torch.zeros(len(ch), 1, dtype=torch.long, device=dev), S=a.S, inner=inner, tail=(model.ctc_tail if a.text_tail else 0))
            model.want_ctc = was
            pred = model.num_head(model.skill_state).argmax(-1).cpu()
            ok += sum(int(p) == n_ for p, (_, n_) in zip(pred.tolist(), ch))
        res[name] = ok / max(len(items), 1)
    print("   ARITHMETIC SKILL (answer held in the state before speaking): " + "  ".join(f"{k_} {v:.2f}" for k_, v in res.items()), flush=True)


def eval_B(it, frac, final=False):
    global best
    skill_eval()
    sim_t, f = eval_reply("train", train_s); sim_u, _ = eval_reply("UNSEEN", test_un)
    fails_all.clear(); fails_all.update(f)
    eval_understand("UNSEEN", test_un, 24)
    r, o = reply_gap(train_s); print(f"   listening: reply loss with the right sound {r:.2f} vs another sound {o:.2f} (gap {o-r:+.2f})", flush=True)
    save(a.out)
    global bad
    if sim_u > best + a.min_gain: bad = 0
    else: bad += 1
    if sim_u > best: best = sim_u; save(a.out + ".best")
    if a.patience and bad >= a.patience and not final:
        return f"plateau: no gain over {bad} checkpoints (best unseen answer similarity {best:.3f}); saved {a.out} and {a.out}.best"
    return None


print("=== B: LEARN TO ANSWER (comprehension kept on) ===", flush=True)
run_stage("B", left() - 20, make_B, eval_B)
print(f"done in {(time.time()-T0)/60:.1f} min", flush=True)
