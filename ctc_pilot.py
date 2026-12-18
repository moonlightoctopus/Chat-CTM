"""Pilot: can the CTM learn to understand speech if it is taught WHILE it listens (streaming CTC comprehension)?
Training-only probe: single voice, words then sentences.  Reports greedy-decoded transcripts for TRAIN and UNSEEN sentences
(unseen = never heard, built from known words) so it measures real understanding, not memory.
   python ctc_pilot.py data_sapi4.pt --words words_sapi4.pt --n 512 --iters 600"""
import argparse, random, re, time, difflib, torch, torch.nn.functional as F
from ctm import CTM

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("--words"); ap.add_argument("--voice", default="d0")
ap.add_argument("--n", type=int, default=512); ap.add_argument("--k_local", type=int, default=16); ap.add_argument("--g", type=float, default=1.1)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--iters", type=int, default=600)
ap.add_argument("--threads", type=int, default=6); ap.add_argument("--tail", type=int, default=40); ap.add_argument("--hold", type=float, default=0.15)
ap.add_argument("--eval_every", type=int, default=100); ap.add_argument("--out", default=None); ap.add_argument("--ckpt", action="store_true")
ap.add_argument("--init", default=None); ap.add_argument("--aug", action="store_true"); ap.add_argument("--word_frac", type=float, default=0.3)
a = ap.parse_args()
torch.manual_seed(0); random.seed(0); torch.set_num_threads(a.threads)
dev = "cuda" if torch.cuda.is_available() else "cpu"
BLANK = 256
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower().replace("-", " "))).strip()

items = []                                     # (mel, text, kind, pair)
stats = None
for path, kind in [(a.data, "sent"), (a.words, "word")]:
    if not path: continue
    d = torch.load(path); stats = stats or d["stats"]
    for m, me in zip(d["mels"], d["meta"]):
        if me["tag"] == a.voice: items.append((m, clean(me["prompt"]), kind, (kind, me["pair"])))
mean, std = stats["mean"], stats["std"]
sil = ((stats["floor"] - mean) / std)
sent_pairs = sorted({p for _, _, k, p in items if k == "sent"}); random.Random(1).shuffle(sent_pairs)
unseen = set(sent_pairs[: int(len(sent_pairs) * a.hold)])
train = [i for i, it in enumerate(items) if it[3] not in unseen]
test_un = [i for i, it in enumerate(items) if it[3] in unseen]
train_w = [i for i in train if items[i][2] == "word"]; train_s = [i for i in train if items[i][2] == "sent"]
print(f"{len(train_s)} train sentences, {len(train_w)} words, {len(test_un)} unseen sentences; device {dev}", flush=True)

model = CTM(n=a.n, k_local=a.k_local, g=a.g, plastic=False).to(dev)
if a.init: print("init", model.load_state_dict(torch.load(a.init)["model"], strict=False))
model.silence.copy_(sil); model.ckpt = a.ckpt; model.want_ctc = True
print("params", sum(p.numel() for p in model.parameters()), flush=True)


def batch(ids, aug=False):
    ms = [((items[i][0].float() - mean) / std) for i in ids]
    if aug:
        ms = [m * (1 + 0.1 * torch.randn(1)) + 0.1 * torch.randn(1) for m in ms]
    T = max(len(m) for m in ms) + a.tail
    M = sil.expand(len(ms), T, -1).clone()
    for k, m in enumerate(ms): M[k, : len(m)] = m
    lens = torch.tensor([len(m) + a.tail for m in ms])
    Y = [torch.tensor(list(items[i][1].encode("latin1"))) for i in ids]
    return M.to(dev), lens, Y


def ctc_loss(ids, aug=False):
    M, lens, Y = batch(ids, aug)
    model.encode(M)
    lp = F.log_softmax(model.ctc, -1).transpose(0, 1)
    tl = torch.tensor([len(y) for y in Y])
    return F.ctc_loss(lp, torch.cat(Y), lens, tl, blank=BLANK, zero_infinity=True)


def decode(ids):
    M, lens, _ = batch(ids)
    with torch.no_grad():
        model.encode(M)
        best = model.ctc.argmax(-1).cpu()
    out = []
    for b in range(len(ids)):
        s, prev = [], BLANK
        for t in range(int(lens[b])):
            c = int(best[b, t])
            if c != prev and c != BLANK: s.append(c)
            prev = c
        out.append(bytes(s).decode("latin1"))
    return out


def evaluate(name, ids, n=40, show=2):
    ids = random.Random(5).sample(ids, min(n, len(ids)))
    hyp = decode(ids); ex = sim = 0
    for i, h in zip(ids, hyp):
        ex += h == items[i][1]; sim += difflib.SequenceMatcher(None, h, items[i][1]).ratio()
    ex /= len(ids); sim /= len(ids)
    ee = "   e.g. " + " | ".join(f"'{items[i][1]}' -> '{h}'" for i, h in list(zip(ids, hyp))[:show])
    print(f"   {name:9s} exact {ex:.2f} similarity {sim:.2f}{ee}", flush=True)
    return ex, sim


def listening_gap(ids, n=16):
    ids = random.Random(6).sample(ids, min(n, len(ids)))
    other = ids[7 % len(ids):] + ids[: 7 % len(ids)]
    def lossfor(mel_ids, txt_ids):
        M, lens, _ = batch(mel_ids); _, _, Y = batch(txt_ids)
        with torch.no_grad():
            model.encode(M)
            lp = F.log_softmax(model.ctc, -1).transpose(0, 1)
            return F.ctc_loss(lp, torch.cat(Y), lens, torch.tensor([len(y) for y in Y]), blank=BLANK, zero_infinity=True).item()
    return lossfor(ids, ids), lossfor(other, ids)


params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(a.iters, 40), pct_start=0.1)
t0 = time.time(); run = []; ema = None
for it in range(1, a.iters + 1):
    model.train()
    nw = int(a.bs * a.word_frac) if train_w else 0
    ids = random.sample(train_w, nw) + random.sample(train_s, a.bs - nw)
    loss = ctc_loss(ids, aug=a.aug)
    if ema is not None and loss.item() > 2.5 * ema + 1: opt.zero_grad(); continue       # spike guard
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
    ema = loss.item() if ema is None else 0.95 * ema + 0.05 * loss.item(); run.append(loss.item())
    if it % 25 == 0:
        print(f"it {it:5d} ctc {sum(run)/len(run):.3f}  [{time.time()-t0:.0f}s]", flush=True); run = []
    if it % a.eval_every == 0 or it == a.iters:
        model.eval()
        evaluate("words", train_w); evaluate("train", train_s); evaluate("UNSEEN", test_un)
        r, o = listening_gap(train_s); print(f"   listening: ctc loss right sound {r:.2f} vs other sound {o:.2f} (gap {o - r:+.2f})", flush=True)
        if a.out:
            torch.save(dict(model=model.state_dict(), stats=stats, cfg=dict(n=a.n, k_local=a.k_local, g=a.g, stack=1, S=4)), a.out)
