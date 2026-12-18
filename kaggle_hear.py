"""HEARING ALONE (2026-12-11, BRAIN.md: the auditory cortex gets a long childhood of listening before speech).
The 3D grid is frozen; only the hearing area and hearing head learn, with ordinary fast GPU parts, so a Kaggle T4 can give them many times more practice
than the joint training does.  The result is transplanted back into the full model (evalout/graft_hear.py).
  python kaggle_hear.py ARM DATA_DIR OUT_DIR MINUTES        ARM: base | predict | big | bigpredict
Every practice sentence that contains one of the 300 test-only words is removed first (data_und_words had practised 222 of them)."""
import difflib, json, math, os, random, sys, time
import torch
import torch.nn.functional as F
import stream as S_
import hear_area as HA

ARMS = dict(base=dict(h=384, layers=2, predict=False), predict=dict(h=384, layers=2, predict=True),
            big=dict(h=640, layers=3, predict=False), bigpredict=dict(h=640, layers=3, predict=True))
TRAIN = ["data_p17r", "data_p18", "data_p19", "data_p20", "data_math", "data_math2", "data_und", "data_und2", "data_und_words", "data_und3"]
TESTS = ["data_und_farcol", "data_und_farwho", "data_und_farme", "data_und_col", "data_und_who"]
FILL = {"the", "is", "a", "and", "you", "have", "your", "name", "like", "i", "my", "what", "who", "has", "do", "does", "color", "yes", "no"}
PRED_W, TAIL, NONE = 0.1, 40, 257


def main():
    arm, data_dir, out_dir, minutes = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    smoke = os.environ.get("HEAR_SMOKE") == "1"                                  # on a PC: two small files, a tiny batch, a few steps
    A = ARMS[arm]; dev = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(7); torch.manual_seed(7)
    log = lambda s: print(f"[{arm} {((time.time() - t0) / 60):6.1f} min] {s}", flush=True)
    t0 = time.time()
    far = set(json.load(open("far_words.json")))
    ck = torch.load(os.path.join(data_dir, "init_nTr5.pt"), map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
    m = S_.build(cfg); m.load_state_dict(ck["model"]); sil = (st["floor"] - st["mean"]) / st["std"]; m.silence.copy_(sil)
    m.eval().requires_grad_(False); m.chunk = 64; m.to(dev); sil = sil.to(dev)
    area = HA.HearArea(m.C * m.G * m.G, 40, h=A["h"], layers=A["layers"], predict=A["predict"])
    old = {k: v for k, v in ck["model"].items() if k.startswith("hear_area.")}
    old = {k[len("hear_area."):]: v for k, v in old.items()}
    if A["h"] == 384: area.load_state_dict(old, strict=False)                     # carry on from the model's own hearing area
    else:                                                                        # the bigger one starts its recurrent part fresh, but keeps the way in
        area.load_state_dict({k: v for k, v in old.items() if k.startswith(("pin.", "snd."))}, strict=False)
    area._gg = False; area.to(dev).train()
    head = torch.nn.Linear(m.hear_head.in_features, 257); head.load_state_dict(m.hear_head.state_dict()); head.to(dev)
    log(f"hearing area {A['layers']} x {A['h']}, next-sound practice {'ON' if A['predict'] else 'off'}, {sum(p.numel() for p in area.parameters()) / 1e6:.2f} M weights, {dev}")

    def load(name):
        return [(x, say) for x, _, say in S_.load_items_norm(os.path.join(data_dir, name + ".pt"), ["v0", "v1", "v2", "v3"], 2, st)]
    train = []
    for n in (["data_und", "data_und_words"] if smoke else TRAIN):
        its = load(n); keep = [(x.half(), s) for x, s in its if s and not (set(s.split()) & far)]
        log(f"{n}: {len(keep)} sentences ({len(its) - len(keep)} with a test-only word removed)"); train += keep
    tests = {n: load(n)[: (8 if smoke else 400)] for n in TESTS}
    train.sort(key=lambda it: len(it[0]))                                        # neighbours in length share a batch: little padding
    B = 4 if smoke else 64
    buckets = [train[i:i + B] for i in range(0, len(train) - B + 1, B)]
    log(f"{len(train)} practice sentences, {len(buckets)} batches per pass")

    def make_batch(items, augment):
        gaps = [random.randint(5, 45) if augment else 20 for _ in items]
        xs = []
        for x, _ in items:
            x = x.float()
            if augment:
                f = random.uniform(0.9, 1.1)                                     # speaking speed, loudness
                x = F.interpolate(x.T[None], size=max(8, round(len(x) * f)), mode="linear", align_corners=False)[0].T
                x = x * random.uniform(0.9, 1.1) + random.gauss(0, 0.1)
            xs.append(x)
        T = max(g + len(x) for g, x in zip(gaps, xs)) + TAIL
        T = (T + 31) // 32 * 32
        M = sil.cpu() + 0.3 * torch.randn(len(items), T, 40)
        for b, (g, x) in enumerate(zip(gaps, xs)):
            M[b, g:g + len(x)] = x
            if augment:
                for _ in range(2):
                    w = random.randint(0, 6); f0 = random.randint(0, 40 - w); M[b, g:g + len(x), f0:f0 + w] = 0.0
                    w = random.randint(0, min(8, len(x) // 6)); s0 = g + random.randint(0, max(0, len(x) - w)); M[b, s0:s0 + w] = sil.cpu()
        return M.to(dev), gaps, [len(x) for x in xs]

    def grid(M):                                                                 # what the frozen 3D grid hands to the hearing side
        Bn, T = M.shape[:2]; fb = torch.full((Bn, T), NONE, device=dev)
        with torch.no_grad():
            hs = [M.new_zeros(Bn, m.C, m.G, m.G, m.G) for _ in range(m.L)]; out_h = []
            for s in range(0, T, m.chunk):
                out = m._chunk(M[:, s:s + m.chunk], fb[:, s:s + m.chunk], *hs); out_h.append(out[1]); hs = list(out[2:])
        return torch.cat(out_h, 1)

    def letters(M):
        h = grid(M)
        return head(h) + area(h, M, sil)

    def evaluate():
        area.eval(); res = {}; examples = []
        with torch.no_grad():
            for name, its in tests.items():
                sim = need_n = got = near = 0.0
                for i in range(0, len(its), B):
                    part = its[i:i + B]; torch.manual_seed(1000 + i)
                    M, gaps, lens = make_batch(part, False); best = letters(M).argmax(-1).cpu()
                    for b, (x, say) in enumerate(part):
                        s, pv = [], None
                        for c in best[b, gaps[b]:gaps[b] + lens[b] + 20].tolist():
                            if c != pv and c < 256: s.append(chr(c))
                            pv = c
                        s = "".join(s); sim += difflib.SequenceMatcher(None, s, say).ratio()
                        heard = s.split()
                        for w in set(say.split()) - FILL:
                            need_n += 1; got += w in heard
                            near += max([difflib.SequenceMatcher(None, w, y).ratio() for y in heard] or [0.0])
                        if i == 0 and b == 0: examples.append((name, say, s))
                res[name.replace("data_und_", "")] = (sim / len(its), got / max(1, need_n), near / max(1, need_n))
        area.train()
        return res, examples

    params = list(area.parameters()) + list(head.parameters())
    base_lr = 4e-4 if A["h"] == 384 else 1.2e-3
    opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=1e-2)
    history = []

    def report(it, tag):
        res, ex = evaluate()
        log(f"TEST at step {it} ({tag}): " + " | ".join(f"{k}: letters {v[0]:.3f} words {v[1]:.3f} near {v[2]:.3f}" for k, v in res.items()))
        for name, say, s in ex[:3]: log(f"   said '{say}'  heard '{s}'")
        history.append(dict(step=it, minutes=(time.time() - t0) / 60, res=res))
        torch.save(dict(area={k: v.cpu() for k, v in area.state_dict().items()}, head={k: v.cpu() for k, v in head.state_dict().items()}, arm=arm, cfg=A, history=history),
                   os.path.join(out_dir, f"hear_{arm}.pt"))

    report(0, "start")
    start = time.time(); dur = minutes * 60; next_eval = start + 20 * 60; it = 0; order = []; acc = [0.0, 0.0, 0]
    while time.time() - start < dur:
        if not order: order = random.sample(range(len(buckets)), len(buckets))
        items = buckets[order.pop()]
        frac = (time.time() - start) / dur
        lr = base_lr * min(1.0, (it + 1) / 500) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups: g["lr"] = lr
        M, gaps, lens = make_batch(items, True)
        logits = letters(M)
        lp = F.log_softmax(logits, -1)
        il = [n + TAIL for n in lens]; L = max(il)
        seg = torch.stack([F.pad(lp[b, gaps[b]:gaps[b] + il[b]], (0, 0, 0, L - il[b])) for b in range(len(items))], 1)
        tg = [torch.tensor(list(s.encode("latin1"))) for _, s in items]
        ctc = F.ctc_loss(seg, torch.cat(tg).to(dev), torch.tensor(il), torch.tensor([len(t) for t in tg]), blank=256, zero_infinity=True)
        loss = ctc + (PRED_W * area.pred_loss if A["predict"] else 0.0)
        if not bool(torch.isfinite(loss)): opt.zero_grad(); continue
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); it += 1
        acc[0] += ctc.item(); acc[1] += area.pred_loss.item() if A["predict"] else 0.0; acc[2] += 1
        if it % 200 == 0 or (smoke and it % 3 == 0):
            log(f"step {it} hear-ctc {acc[0] / acc[2]:.3f}" + (f" next-sound {acc[1] / acc[2]:.3f}" if A["predict"] else "") + f" ({(time.time() - start) / it:.2f} s/step)"); acc = [0.0, 0.0, 0]
        if time.time() > next_eval: report(it, "progress"); next_eval = time.time() + 20 * 60
    report(it, "final")
    log("DONE")


if __name__ == "__main__":
    main()
