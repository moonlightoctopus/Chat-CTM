"""Loss construction without GPU round trips.

The original training loop built its per-token weights, the 'surprise' factors, the answer / kind rows and the CTC segments with Python loops that
touched GPU tensors (boolean-mask assignments and float() calls = about a hundred synchronisations per step).  Here everything that depends only on the
BATCH LAYOUT (windows, targets) is prepared on the CPU - in the data thread, while the GPU is busy with the previous step - and the GPU only does tensor maths.
`python stream.py lossverify` checks the result against the original code (same loss, same gradients)."""
import torch, torch.nn.functional as F


def prep(wins, TG, a, S, LATENCY, QUIET, ans, kmap, kinds, recipe):
    """everything the loss needs that depends only on the batch layout -> dict of CPU tensors"""
    B, T = TG.shape; nw = sum(len(ws) for ws in wins)
    tw = torch.ones(B, T)
    if recipe is not None and "token_weights" in recipe:                    # the recipe's own per-token loss weights (CPU hook, as before)
        w_ = recipe["token_weights"](TG.detach().cpu(), wins, S, LATENCY, QUIET).float()
        if w_.shape != TG.shape or not bool(torch.isfinite(w_).all()): raise ValueError("recipe token_weights() returned a bad shape / non-finite values")
        tw = tw * w_.clamp(0.0, 50.0)
    if a.reply_quiet != 1.0:                                                # quiet moments INSIDE a reply count more (the stop / continue decisions)
        for b, ws in enumerate(wins):
            for (p0, pend, rend, reply, say) in ws:
                lo, hi = pend + LATENCY, min(pend + LATENCY + len(reply) * S + 6, T)
                if hi > lo: sl = tw[b, lo:hi]; sl[TG[b, lo:hi] == QUIET] = a.reply_quiet
    for b, ws in enumerate(wins):                                           # the first two letters of a reply carry the DECISION
        for (p0, pend, rend, reply, say) in ws:
            for i in range(min(2, len(reply))): s0 = pend + LATENCY + i * S; tw[b, s0:s0 + S] = a.first_w
    idx_seg = torch.full((B, T), nw, dtype=torch.long); idx_fac = torch.full((B, T), nw, dtype=torch.long); cnt = torch.zeros(nw); k = 0
    ab, at, ag, kb, kt, kg = [], [], [], [], [], []; c_b, c_p0, c_il, c_tg, c_tl = [], [], [], [], []
    for b, ws in enumerate(wins):
        for (p0, pend, rend, reply, say) in ws:
            lo, hi = pend + LATENCY, min(rend, T)
            if hi > lo: idx_seg[b, lo:hi] = k; cnt[k] = hi - lo
            if min(rend, T) > pend: idx_fac[b, pend:min(rend, T)] = k
            k += 1
            r0 = pend + max(1, LATENCY - 6); r1 = min((rend - 4) if a.aux_span == "full" else (pend + LATENCY), T)
            if r1 > r0:
                if reply in ans: n = r1 - r0; ab += [b] * n; at += range(r0, r1); ag += [ans[reply]] * n
                if kmap is not None and say in kmap: n = r1 - r0; kb += [b] * n; kt += range(r0, r1); kg += [kinds.index(kmap[say])] * n
            e = min(pend + 40, T); y = list(say.encode("latin1")) or [32]
            c_b.append(b); c_p0.append(p0); c_il.append(e - p0); c_tg += y; c_tl.append(len(y))
    L = max(c_il) if c_il else 1; pos = (torch.tensor(c_p0)[:, None] + torch.arange(L)[None, :]).clamp(max=T - 1) if c_il else torch.zeros(0, L, dtype=torch.long)
    t_ = lambda v: torch.tensor(v, dtype=torch.long)
    return dict(nw=nw, tw=tw, idx_seg=idx_seg.reshape(-1), idx_fac=idx_fac.reshape(-1), cnt=cnt, aux=(t_(ab), t_(at), t_(ag)), kind=(t_(kb), t_(kt), t_(kg)),
                ctc=(t_(c_b), pos, t_(c_il), t_(c_tg), t_(c_tl)))


def to_device(pre, dev):
    """one hop to the GPU for everything (small tensors)"""
    mv = lambda v: tuple(x.to(dev, non_blocking=True) for x in v) if isinstance(v, tuple) else (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v)
    out = {k: mv(v) for k, v in pre.items()}
    out["ctc_cpu"] = (pre["ctc"][2], pre["ctc"][4]); return out


def compute(logits, hear, aux, kd, TG, pre, a, w):
    """-> ce, ctc, aux_loss, kind_loss (GPU tensors, no synchronisation)"""
    B, T = TG.shape; dev = logits.device; nw = pre["nw"]
    ct = F.cross_entropy(logits.reshape(-1, 257), TG.reshape(-1), weight=w, ignore_index=-100, reduction="none")
    tw = pre["tw"]
    if a.surprise_w > 0 and nw > 0:                                          # a 'feeling' of being wrong: exchanges it got badly wrong are learnt from harder
        sums = torch.zeros(nw + 1, device=dev).index_add_(0, pre["idx_seg"], ct.detach()); v = sums[:nw] / pre["cnt"].clamp(min=1); ms = v.mean() + 1e-6
        fac = (1 + a.surprise_w * ((v / ms).clamp(max=4.0) - 1)).clamp(min=0.3)
        tw = tw * torch.cat([fac, torch.ones(1, device=dev)])[pre["idx_fac"]].view(B, T)
    twf = tw.reshape(-1)
    ce = (ct * twf).sum() / ((w[TG.clamp(min=0).reshape(-1)] * (TG.reshape(-1) >= 0)) * twf).sum()
    aux_loss = torch.zeros((), device=dev)
    if aux is not None and a.aux_w > 0 and len(pre["aux"][0]): ib, it_, ig = pre["aux"]; aux_loss = F.cross_entropy(aux[ib, it_], ig)
    kind_loss = torch.zeros((), device=dev)
    if kd is not None and len(pre["kind"][0]): ib, it_, ig = pre["kind"]; kind_loss = F.cross_entropy(kd[ib, it_], ig)
    lp = F.log_softmax(hear, -1); cb, pos, il, tg, tl = pre["ctc"]; seg = lp[cb[:, None], pos].permute(1, 0, 2)
    ctc = F.ctc_loss(seg, tg, pre["ctc_cpu"][0], pre["ctc_cpu"][1], blank=256, zero_infinity=True)
    return ce, ctc, aux_loss, kind_loss


# ---------------------------------------------------------------------------------------------- the ORIGINAL code, kept for the check only
def original(logits, hear, aux, kd, TG, wins, a, w, S, LATENCY, QUIET, ans, KMAP, KINDS, recipe=None):
    dev = logits.device
    tw = torch.ones(TG.shape, device=dev)
    if recipe is not None and "token_weights" in recipe:
        w_ = recipe["token_weights"](TG.detach().cpu(), wins, S, LATENCY, QUIET).to(dev).float(); tw = tw * w_.clamp(0.0, 50.0)
    if a.reply_quiet != 1.0:
        for b, ws in enumerate(wins):
            for (p0, pend, rend, reply, say) in ws:
                lo_, hi_ = pend + LATENCY, min(pend + LATENCY + len(reply) * S + 6, TG.shape[1]); sl = tw[b, lo_:hi_]; sl[TG[b, lo_:hi_] == QUIET] = a.reply_quiet
    for b, ws in enumerate(wins):
        for (p0, pend, rend, reply, say) in ws:
            for i in range(min(2, len(reply))): s0 = pend + LATENCY + i * S; tw[b, s0:s0 + S] = a.first_w
    ct = F.cross_entropy(logits.reshape(-1, 257), TG.reshape(-1), weight=w, ignore_index=-100, reduction="none")
    if a.surprise_w > 0:
        ctd = ct.detach().view(TG.shape); sv = []
        for b, ws in enumerate(wins):
            for (p0, pend, rend, reply, say) in ws:
                seg = ctd[b, pend + LATENCY:rend]; sv.append((b, pend, rend, float(seg.mean()) if len(seg) else 0.0))
        ms = sum(x[3] for x in sv) / max(1, len(sv)) + 1e-6
        for b, pend, rend, v in sv: tw[b, pend:rend] *= max(0.3, 1 + a.surprise_w * (min(v / ms, 4.0) - 1))
    ce = (ct * tw.reshape(-1)).sum() / ((w[TG.clamp(min=0).reshape(-1)] * (TG.reshape(-1) >= 0)) * tw.reshape(-1)).sum()
    aux_loss = torch.zeros((), device=dev)
    if aux is not None and a.aux_w > 0:
        rows, tg2 = [], []
        for b, ws in enumerate(wins):
            for (p0, pend, rend, reply, say) in ws:
                if reply in ans:
                    for t_ in range(pend + max(1, LATENCY - 6), min((rend - 4) if a.aux_span == 'full' else (pend + LATENCY), aux.shape[1])): rows.append((b, t_)); tg2.append(ans[reply])
        if rows: ix = torch.tensor(rows, device=dev); aux_loss = F.cross_entropy(aux[ix[:, 0], ix[:, 1]], torch.tensor(tg2, device=dev))
    lp = F.log_softmax(hear, -1); segs, tg, il, tl = [], [], [], []
    for b, ws in enumerate(wins):
        for (p0, pend, _, _, say) in ws:
            e = min(pend + 40, lp.shape[1]); segs.append(lp[b, p0:e]); il.append(e - p0)
            y = torch.tensor(list(say.encode("latin1")) or [32]); tg.append(y); tl.append(len(y))
    L = max(il); seg = torch.stack([F.pad(s, (0, 0, 0, L - len(s))) for s in segs], 1)
    ctc = F.ctc_loss(seg, torch.cat(tg).to(dev), torch.tensor(il), torch.tensor(tl), blank=256, zero_infinity=True)
    kind_loss = torch.zeros((), device=dev)
    if kd is not None:
        rows, tg3 = [], []
        for b, ws in enumerate(wins):
            for (p0, pend, rend, reply, say) in ws:
                if say in KMAP:
                    for t_ in range(pend + max(1, LATENCY - 6), min((rend - 4) if a.aux_span == 'full' else (pend + LATENCY), kd.shape[1])): rows.append((b, t_)); tg3.append(KINDS.index(KMAP[say]))
        if rows: ix = torch.tensor(rows, device=dev); kind_loss = F.cross_entropy(kd[ix[:, 0], ix[:, 1]], torch.tensor(tg3, device=dev))
    return ce, ctc, aux_loss, kind_loss


def verify(dev="cpu"):
    """python stream.py lossverify : real batches, random network outputs; the new code must give the same four losses and the same gradients"""
    import random, types, stream, chat_synth16
    items, st = stream.load_items("data_p16r.pt", ["v0", "v1", "v2"], 2); stream.STRIDE = 2; stream.S = 2; stream.LATENCY = 12
    sil = ((st["floor"] - st["mean"]) / st["std"])[None]; ans = {r: i for i, r in enumerate(sorted({r_ for _, r_, _ in items}))}
    import re
    c2 = lambda q: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", q.lower())).strip(); kmap = {c2(q): k for q, k in chat_synth16.kind_of().items()}; kinds = sorted(set(kmap.values()))
    a = types.SimpleNamespace(reply_quiet=5.0, first_w=3.0, surprise_w=0.5, aux_w=0.5, kind_w=0.5, aux_span="full", quiet_w=0.2)
    w = torch.ones(257, device=dev); w[stream.QUIET] = a.quiet_w; worst = 0.0
    for trial in range(4):
        random.seed(trial); torch.manual_seed(trial); M, FB, TG, wins = stream.batch(items, sil, 6, 3, 0.0)
        n = (-TG.shape[1]) % 32; TG = torch.cat([TG, torch.full((TG.shape[0], n), -100, dtype=TG.dtype)], 1); B, T = TG.shape
        outs = [torch.randn(B, T, 257, requires_grad=True), torch.randn(B, T, 257, requires_grad=True), torch.randn(B, T, len(ans), requires_grad=True), torch.randn(B, T, len(kinds), requires_grad=True)]
        lg, hr, ax, kd = [o.to(dev) for o in outs]
        for o in (lg, hr, ax, kd): o.retain_grad()
        old = original(lg, hr, ax, kd, TG.to(dev), wins, a, w, 2, 12, stream.QUIET, ans, kmap, kinds); lo = old[0] + 0.5 * old[1] + 0.5 * old[2] + 0.5 * old[3]; lo.backward(); g_old = [o.grad.clone() for o in (lg, hr, ax, kd)]
        for o in (lg, hr, ax, kd): o.grad = None
        pre = to_device(prep(wins, TG, a, 2, 12, stream.QUIET, ans, kmap, kinds, None), dev)
        new = compute(lg, hr, ax, kd, TG.to(dev), pre, a, w); ln = new[0] + 0.5 * new[1] + 0.5 * new[2] + 0.5 * new[3]; ln.backward()
        d = [abs(float(x) - float(y)) for x, y in zip(old, new)]; gd = [float((o - o2.grad).abs().max() / o.abs().max().clamp(min=1e-12)) for o, o2 in zip(g_old, (lg, hr, ax, kd))]
        worst = max(worst, max(d), max(gd))
        print(f"batch {trial}: ce/ctc/aux/kind old {[round(float(x), 5) for x in old]} | max loss diff {max(d):.1e} | max relative gradient diff {max(gd):.1e}", flush=True)
    print("LOSS VERIFY", "PASSED" if worst < 1e-4 else "FAILED", f"(worst {worst:.1e})", flush=True)
