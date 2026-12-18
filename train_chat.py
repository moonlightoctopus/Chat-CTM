"""Train CTM: speech in -> text reply out.   python train_chat.py data_toy.pt --iters 1000"""
import argparse, time, random
import torch
import torch.nn.functional as F
from ctm import CTM, EOS

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("--iters", type=int, default=1000)
ap.add_argument("--n", type=int, default=256); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--S", type=int, default=4)
ap.add_argument("--holdout_tag", default="dfast"); ap.add_argument("--static", action="store_true")
ap.add_argument("--ckpt", action="store_true"); ap.add_argument("--out", default="ctm.pt")
ap.add_argument("--eval_every", type=int, default=100); ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--geo", action="store_true", help="neurons move with co-firing + periodic sleep/rewiring")
ap.add_argument("--geo_every", type=int, default=10); ap.add_argument("--sleep_every", type=int, default=100)
ap.add_argument("--geo_start", type=int, default=0, help="iteration at which moving/sleep/rewiring begins")
ap.add_argument("--stack", type=int, default=1, help="cochlea frames per network step (2 = 20 ms steps)")
ap.add_argument("--first_w", type=float, default=1.0, help="loss weight on the first 3 reply characters (where the heard content decides)")
ap.add_argument("--init", default=None, help="start from a saved state_dict (strict=False)")
ap.add_argument("--eta0", type=float, default=0.0, help="initial Hebbian rate; 0 = plasticity grows in only as far as it helps")
ap.add_argument("--cur_every", type=int, default=0, help="if >0: add --cur_step prompts every this many iterations (no loss gate)")
ap.add_argument("--holdout_frac", type=float, default=0.0, help="fraction of prompts never trained on, to measure replies to unseen prompts")
ap.add_argument("--aug", action="store_true", help="augment cochlea input: time-stretch, gain, noise, band/time masks")
ap.add_argument("--curriculum", action="store_true"); ap.add_argument("--cur_start", type=int, default=4)
ap.add_argument("--cur_step", type=int, default=4); ap.add_argument("--cur_loss", type=float, default=0.4)
ap.add_argument("--plastic_start", type=int, default=0, help="iteration at which fast/slow plasticity switches on")
ap.add_argument("--pred_w", type=float, default=0.0, help="weight of the predict-the-next-sound loss")
ap.add_argument("--fb_drop", type=float, default=0.0, help="fraction of samples whose previous-character feedback is blanked (forces use of the audio)")
ap.add_argument("--contrast", type=float, default=0.0, help="weight of the shuffled-audio margin loss")
ap.add_argument("--margin", type=float, default=0.5)
ap.add_argument("--core", default="ctm", choices=["ctm", "ca"], help="ca = cellular-automaton grid core (ca.py)"); ap.add_argument("--ca_g", type=int, default=12); ap.add_argument("--ca_c", type=int, default=8); ap.add_argument("--ca_hex", action="store_true", help="hexagonal layers (19-cell hex neighbourhood per layer)")
ap.add_argument("--k_local", type=int, default=32); ap.add_argument("--g", type=float, default=1.1)
a = ap.parse_args()
torch.set_num_threads(a.threads)
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); random.seed(0)

def load_data(spec):
    """one or more comma-separated .pt files (e.g. espeak + windows voices); pairs are matched by prompt text;
    normalisation statistics are recomputed over everything"""
    ds = [torch.load(f) for f in spec.split(",")]
    mels_, meta_, pid = [], [], {}
    for dd in ds:
        for m, me in zip(dd["mels"], dd["meta"]):
            me = dict(me); me["pair"] = pid.setdefault(me["prompt"], len(pid)); me["id"] = f"{len(meta_)}_{me['id']}"
            mels_.append(m); meta_.append(me)
    allm = torch.cat([m.float() for m in mels_])
    return dict(mels=mels_, meta=meta_, stats=dict(mean=allm.mean(0), std=allm.std(0) + 1e-3, floor=allm.min(0).values))

d = load_data(a.data)
st = d["stats"]
norm = lambda m: ((m.float() - st["mean"]) / st["std"])
mels = [norm(m) for m in d["mels"]]
tgt = [torch.tensor(list(m["reply"].encode("latin1")) + [EOS]) for m in d["meta"]]
tr = [i for i, m in enumerate(d["meta"]) if m["tag"] != a.holdout_tag]
ho = [i for i, m in enumerate(d["meta"]) if m["tag"] == a.holdout_tag]
unseen = []
if a.holdout_frac > 0:                                    # whole prompts the model never trains on
    allp = sorted({m["pair"] for m in d["meta"]}); rr = random.Random(1); rr.shuffle(allp)
    un_pairs = set(allp[: int(a.holdout_frac * len(allp))])
    unseen = [i for i, m in enumerate(d["meta"]) if m["pair"] in un_pairs and m["tag"] in ("d0", "z0")]
    tr = [i for i in tr if d["meta"][i]["pair"] not in un_pairs]; ho = [i for i in ho if d["meta"][i]["pair"] not in un_pairs]
print(f"device {dev}; train {len(tr)} utterances, held-out speed/voice ({a.holdout_tag}) {len(ho)}, unseen prompts {len(unseen)}")

if a.core == "ca":
    from ca import CACore
    model = CACore(G=a.ca_g, C=a.ca_c, n_mel=40 * a.stack, plastic=not a.static, hex=a.ca_hex).to(dev)
else:
    model = CTM(n=a.n, n_mel=40 * a.stack, plastic=not a.static, k_local=a.k_local, g=a.g).to(dev)
sil40 = (st["floor"] - st["mean"]) / st["std"]
model.silence.copy_(sil40.repeat(a.stack))
S_eff = max(1, a.S // a.stack)                      # network steps per emitted character
model.ckpt = a.ckpt
if a.init:
    _ck = torch.load(a.init, map_location=dev); _ck = _ck["model"] if isinstance(_ck, dict) and "model" in _ck else _ck   # checkpoints saved by this script wrap the weights
    print("init:", model.load_state_dict(_ck, strict=False))
if model.can_plastic: model.eta.data.fill_(a.eta0)
print("params", sum(p.numel() for p in model.parameters()), "edges", model.E)

def augment(x):
    """x: (T,40) normalised cochlea. Mimics other speakers/speeds/rooms so the net can't memorise one voice."""
    T = x.shape[0]
    f = random.uniform(0.85, 1.15)
    x = F.interpolate(x.T[None], size=max(8, round(T * f)), mode="linear", align_corners=False)[0].T
    x = x + random.gauss(0, 0.3) + 0.1 * torch.randn_like(x)
    if random.random() < 0.5:
        w = random.randint(1, 4); b = random.randint(0, 40 - w); x = x.clone(); x[:, b:b + w] = sil40[b:b + w]
    if random.random() < 0.5 and x.shape[0] > 30:
        w = random.randint(2, 10); b = random.randint(0, x.shape[0] - w); x = x.clone(); x[b:b + w] = sil40
    return x

def batch(ids, aug=False):
    xs = [augment(mels[i]) if aug else mels[i] for i in ids]
    Ta = max(len(x) for x in xs)
    Ta += (-Ta) % a.stack
    M = torch.stack([torch.cat([sil40.expand(Ta - len(x), -1), x]) for x in xs])   # left-pad with silence
    M = M.reshape(len(ids), Ta // a.stack, 40 * a.stack)
    L = max(len(tgt[i]) for i in ids)
    Y = torch.stack([F.pad(tgt[i], (0, L - len(tgt[i])), value=-100) for i in ids])
    return M.to(dev), Y.to(dev)

@torch.no_grad()
def evaluate(ids, n=40):
    model.eval()
    ids = ids[:: max(1, len(ids) // n)][:n]
    ok = 0; shown = []
    for i in ids:
        M, _ = batch([i])
        out = model.generate(M, S=S_eff)
        want = d["meta"][i]["reply"]
        ok += out == want
        if len(shown) < 4: shown.append((d["meta"][i]["prompt"], want, out))
    model.train()
    return ok / len(ids), shown

opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.iters, pct_start=0.1)
t0 = time.time(); run = [0.0, 0.0, 0]; run_p = 0.0; best = -1.0
# curriculum: begin with a few short prompts, add more whenever the current set is learned
rank = {}
for p in sorted({d["meta"][i]["pair"] for i in tr}, key=lambda p: sum(len(mels[i]) for i in tr if d["meta"][i]["pair"] == p)):
    rank[p] = len(rank)
n_pairs, k_active, last_grow = len(rank), (a.cur_start if a.curriculum else len(rank)), 0
pool = lambda: [i for i in tr if rank[d["meta"][i]["pair"]] < k_active]
for it in range(1, a.iters + 1):
    ids = random.sample(pool(), min(a.bs, len(pool())))
    geo_on = a.geo and it >= a.geo_start
    model.want_pred = a.pred_w > 0
    model.plastic = model.can_plastic and it >= a.plastic_start
    if it == a.plastic_start and model.can_plastic: print(f"   plasticity ON @ {it}", flush=True)
    M, Y = batch(ids, aug=a.aug)
    track = geo_on and it % a.geo_every == 0
    model.track_corr = track
    blind = (torch.rand(len(ids), device=dev) < a.fb_drop) if a.fb_drop > 0 else None
    logits = model(M, Y, S=S_eff, blind=blind)
    ce = F.cross_entropy(logits.reshape(-1, 256), Y.reshape(-1), ignore_index=-100, reduction="none").view(Y.shape)
    wpos = torch.ones(Y.shape[1], device=Y.device); wpos[:3] = a.first_w
    wmask = (Y != -100).float() * wpos
    loss = (ce * wmask).sum() / wmask.sum()
    if a.contrast > 0 and len(ids) >= 4:                  # the same reply must be LESS likely after someone else's sentence
        k = min(16, len(ids)); sub = torch.arange(k, device=dev)
        ls = model(M[sub].roll(1, 0), Y[sub], S=S_eff, blind=None if blind is None else blind[sub])
        ce_s = F.cross_entropy(ls.reshape(-1, 256), Y[sub].reshape(-1), ignore_index=-100, reduction="none").view(k, -1)
        vm = (Y[sub] != -100).float()
        per = lambda c_: (c_ * vm).sum(1) / vm.sum(1)
        diff_reply = (Y[sub].roll(1, 0) != Y[sub]).any(1).float()      # skip pairs whose replies are identical
        gap = per(ce_s) - per(ce[sub])
        closs = (torch.relu(a.margin - gap) * diff_reply).sum() / diff_reply.sum().clamp(min=1)
        loss = loss + a.contrast * closs
    if model.want_pred:                                   # self-supervised: predict the sound k steps ahead
        k = model.pred_k
        ploss = F.mse_loss(model.pred[:, :-k], M[:, k:])
        run_p += ploss.item(); loss = loss + a.pred_w * ploss
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    if track:                                         # brain-like structure change, driven by co-firing
        rho = model.move_neurons()
        if it % a.sleep_every == 0:                   # downtime: keep big changes, erase small, rewire
            info = model.sleep(rho=rho)
            ch = info.pop("changed")
            if ch is not None and model.W in opt.state:
                for k in ("exp_avg", "exp_avg_sq"): opt.state[model.W][k][ch] = 0
            print(f"   sleep @ {it}: " + ", ".join(f"{k}={v:.3g}" for k, v in info.items()), flush=True)
    m = Y != -100
    run[0] += loss.item(); run[1] += (logits.argmax(-1)[m] == Y[m]).float().mean().item(); run[2] += 1
    if it % 25 == 0:
        print(f"it {it:5d} loss {run[0]/run[2]:.3f} char-acc {run[1]/run[2]:.2f} prompts {k_active}/{n_pairs}" + (f" pred-mse {run_p/run[2]:.2f}" if a.pred_w > 0 else "") + f" [{time.time()-t0:.0f}s]", flush=True)
        run_p = 0.0
        if a.curriculum and k_active < n_pairs and ((a.cur_every and it - last_grow >= a.cur_every) or (not a.cur_every and run[0] / run[2] < a.cur_loss and it - last_grow >= 50)):
            k_active = min(n_pairs, k_active + a.cur_step); last_grow = it
        run = [0.0, 0.0, 0]
    if it % a.eval_every == 0 or it == a.iters:
        for name, ids_ in (("train", tr), ("held-out", ho)) + ((("UNSEEN-PROMPTS", unseen),) if unseen else ()):
            acc, shown = evaluate(ids_)
            if name == "train" and acc >= best:                 # keep the best checkpoint, not just the last
                best = acc
                torch.save(dict(model=model.state_dict(), stats=st, cfg=dict(n=a.n, k_local=a.k_local, g=a.g, stack=a.stack, S=a.S, core=a.core, ca_g=a.ca_g, ca_c=a.ca_c)), a.out + ".best")
            print(f"   {name} exact-match reply: {acc:.2f}   e.g. " + " | ".join(f"{q!r}->{o!r} (want {w!r})" for q, w, o in shown[:2]), flush=True)
        torch.save(dict(model=model.state_dict(), stats=st, cfg=dict(n=a.n, k_local=a.k_local, g=a.g, stack=a.stack, S=a.S, core=a.core, ca_g=a.ca_g, ca_c=a.ca_c)), a.out)
