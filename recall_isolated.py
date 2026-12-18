"""recall_isolated.py - ONE FILE, no data, no other files, only PyTorch.   python recall_isolated.py [--quick] [--arm both|memory|none] [--steps N]

A miniature of ChatCTM's "memory across turns" experiment (BRAIN.md, experiment 2).  It makes up its own speech-like sound (every letter is a fixed
pattern over 40 frequency bands, with timing jitter and noise) and trains a small network that HEARS only that sound and ANSWERS letter by letter,
hearing its own letters fed back, exactly like the real model's protocol:

    heard:  "my name is kela"   -> must say "okay"               (the name is made up each time: it cannot be memorised, only remembered)
    heard:  "hello"             -> must say "hi"                 (30% of conversations: something in between)
    heard:  "what is my name"   -> must say "your name is kela"

Two arms, same everything else:
    none    the speaking network only sees the sound NOW and its own letters (it can only remember in its recurrent state)
    memory  it can also LOOK BACK into the sound of EARLIER turns (what the real model calls the recall memory: attention over everything heard
            earlier, found by content + 'how long into that sentence', and trained with a "look here" aid like the real one)
Score = free-running (it hears its own letters, nothing is given) exact answers on names it has never heard.
Expect: 'none' near 0, 'memory' clearly above if lookup + copying has been learned.  Runs on CPU in about 10 min per arm (--quick: 1-2 min, only a smoke test)."""
import argparse, math, random, time
import torch, torch.nn as nn, torch.nn.functional as F

ALPHA = " abcdefghijklmnopqrstuvwxyz"                  # symbol ids 1..27 ; id 0 = nothing / quiet
V, NM, LAT, CAD, HOLD, NPOS = 28, 40, 8, 4, 3, 16       # symbols, sound bands, moments of silence before it answers, moments per spoken letter, moments its own letter is fed back, clock features
sid = lambda ch: ALPHA.index(ch) + 1


def templates(seed=0):                                  # what each letter "sounds like": two bumps over the 40 bands
    g = torch.Generator().manual_seed(seed); m = torch.arange(NM).float()
    c = torch.randint(3, NM - 3, (V, 2), generator=g).float()
    return torch.stack([torch.exp(-((m - a) / 2) ** 2) + torch.exp(-((m - b) / 2) ** 2) for a, b in c])


def names(n, seed):                                     # made-up pronounceable names, 3-5 letters
    r = random.Random(seed); out = set()
    while len(out) < n:
        out.add("".join(r.choice("bcdfghjklmnprstvwz" if i % 2 == 0 else "aeiou") for i in range(r.randint(3, 5))))
    return sorted(out)


def render(text, rng, tm):                              # text -> (n,40) sound, ear labels, centre moment of each character
    parts, labs, cen, n = [], [], [], 0
    for ch in text:
        d = rng.choice((2, 3, 3, 3, 4)); s = sid(ch)
        parts.append(torch.zeros(d, NM) if ch == " " else tm[s][None].expand(d, NM) * rng.uniform(0.8, 1.2))
        labs += [s] * d; cen.append(n + d / 2); n += d
    return torch.cat(parts), labs, cen


def conversation(name, rng, tm, distract):
    turns = [("my name is " + name, "okay")] + ([("hello", "hi")] if distract else []) + [("what is my name", "your name is " + name)]
    t = rng.randint(6, 12); segs, ear, y, fb, look, told = [], [], {}, {}, [], None
    for k, (prompt, reply) in enumerate(turns):
        mel, lab, cen = render(prompt, rng, tm); segs.append((t, mel)); ear.append((t, lab))
        if k == 0: told = [t + c for c in cen]
        t += len(lab); r0 = t + LAT
        for i, ch in enumerate(reply):
            e = r0 + CAD * i; y[e] = sid(ch)
            for j in range(1, HOLD + 1): fb[e + j] = sid(ch)
            if k == len(turns) - 1 and i >= 13: look.append((e, told[11 + i - 13]))      # reply letter -> where that letter was heard in the told sentence
        win = (r0, r0 + CAD * len(reply)); t = r0 + CAD * len(reply) + rng.randint(4, 8)
    return dict(T=t + 8, segs=segs, ear=ear, y=y, fb=fb, look=look, win=win, reply=turns[-1][1], name=name, off=4 + (2 if distract else 0) + 13)


def batch(convs, tm, dev):
    T = max(c["T"] for c in convs); B = len(convs)
    mel = 0.04 * torch.randn(B, T, NM); ear = torch.zeros(B, T, dtype=torch.long); y = torch.zeros(B, T, dtype=torch.long); fb = torch.zeros(B, T, dtype=torch.long)
    rows = []
    for b, c in enumerate(convs):
        for t, m in c["segs"]: mel[b, t:t + len(m)] += m
        for t, l in c["ear"]: ear[b, t:t + len(l)] = torch.tensor(l)
        for t, s in c["y"].items(): y[b, t] = s
        for t, s in c["fb"].items(): fb[b, t] = s
        rows += [(b, t, p) for t, p in c["look"]]
    return mel.to(dev), ear.to(dev), y.to(dev), fb.to(dev), torch.tensor(rows or [(0, 0, 0)], dtype=torch.float32).to(dev)


class Brain(nn.Module):
    def __init__(s, memory, d=64, h=128, dh=48, pointer=False):
        super().__init__()
        s.nogo = None; s.memory, s.dh, s.pointer = memory, dh, pointer; s.temp = 1.0                                           # s.temp > 1: explore more when it samples its own tries
        s.conv = nn.Conv1d(NM, d, 5); s.ear = nn.GRU(d, d, batch_first=True); s.hear = nn.Linear(d, V)         # the ear: sound -> features -> "which letter is being heard"
        s.fbe = nn.Embedding(V, 16); s.cell = nn.GRUCell(d + 16 + 1 + (dh if memory else 0), h); s.out = nn.Linear(h, V)   # the speaking part
        if pointer: s.gate = nn.Linear(h, 1)                                                    # COPY: say a letter straight from what the memory found (pattern completion)
        if memory: s.q = nn.Linear(h, dh); s.k = nn.Linear(d, dh); s.v = nn.Linear(d, dh); s.pos = nn.Linear(2 * NPOS, dh, bias=False)
        s.register_buffer("per", 2.0 ** (torch.arange(NPOS).float() / 2 + 1))

    def forward(s, mel, fb_given=None, sample=False):
        """fb_given (B,T): its own letters as they were spoken (training: the right ones).  None: it runs FREE - hears only its own output."""
        B, T, _ = mel.shape; dev = mel.device
        g = torch.tanh(s.conv(F.pad(mel.transpose(1, 2), (4, 0)))).transpose(1, 2); g, _ = s.ear(g); hl = s.hear(g)
        loud = (mel.mean(-1) > 0.07).float()
        sound = F.max_pool1d(F.pad(loud[:, None], (3, 0)), 4, 1)[:, 0] > 0                                    # sound, with a short hang-over
        idx = torch.arange(T, device=dev)[None].expand(B, T)
        new = sound & ~F.pad(sound, (1, 0))[:, :T]
        clock = (idx - torch.cummax(torch.where(new, idx, torch.full_like(idx, -1)), 1)[0]).float()          # moments since this sentence began
        if s.memory:
            ph = clock[..., None] * 2 * math.pi / s.per
            K = s.k(g) + s.pos(torch.cat([ph.sin(), ph.cos()], -1)); Vv = s.v(g); hp = hl.softmax(-1)
        h = g.new_zeros(B, s.cell.hidden_size); turn = torch.zeros(B, T, dtype=torch.long, device=dev)
        runs = torch.zeros(B, dtype=torch.long, device=dev); quiet = torch.full((B,), 99, device=dev); cur = torch.zeros_like(runs)
        since = torch.full((B,), 16.0, device=dev); held = torch.zeros_like(runs); left = torch.zeros_like(runs)
        logits, att, said, lps, ecs, decs, cps = [], [], [], [], [], [], []; lps_no = []; ecount = torch.zeros_like(runs)
        for t in range(T):
            if fb_given is None: fb_t = torch.where(left > 0, held, torch.zeros_like(held)); left = (left - 1).clamp(min=0)
            else: fb_t = fb_given[:, t]
            active = fb_t != 0
            runs = runs + (active & (quiet >= 8)).long(); quiet = torch.where(active, torch.zeros_like(quiet), quiet + 1)       # a new TURN starts when it begins speaking after a long quiet
            turn[:, t] = runs; cur = torch.where(sound[:, t], torch.maximum(cur, runs), cur)                                  # cur = the turn of the latest sound
            since = torch.where(sound[:, t], torch.zeros_like(since), (since + 1).clamp(max=16))
            x = [g[:, t], s.fbe(fb_t), (since / 16)[:, None]]
            if s.memory:
                ok = sound[:, :t + 1] & (turn[:, :t + 1] < cur[:, None])                                         # only sound from EARLIER turns
                sc = (K[:, :t + 1] * s.q(h)[:, None]).sum(-1) / math.sqrt(s.dh)
                sc = sc.masked_fill(~ok, -1e9); w = sc.softmax(-1) * ok.any(-1, keepdim=True)
                x.append((w[..., None] * Vv[:, :t + 1]).sum(1)); att.append(F.pad(sc, (0, T - t - 1), value=-1e9))
                if sample: cps.append((w[..., None] * hp[:, :t + 1]).sum(1).detach())                 # what its EAR heard at the places its memory looks at: a letter distribution, no teacher involved
            h = s.cell(torch.cat(x, -1), h); lg = s.out(h)
            if s.nogo is not None: go = lg; no = s.nogo(h.detach()); lg = go - no.detach()          # a separate 'do not say that' score, learnt only from losses
            if s.pointer:                                                                          # mix: its own idea of the next letter  and  the letters it HEARD at the places it looks back at
                cp = (w[..., None] * hp[:, :t + 1]).sum(1); gt = torch.sigmoid(s.gate(h)) * ok.any(-1, keepdim=True)
                lg = torch.log((1 - gt) * lg.softmax(-1) + gt * cp + 1e-6)
            logits.append(lg)
            if fb_given is None:
                pred = torch.multinomial((lg / s.temp).softmax(-1), 1)[:, 0] if sample else lg.argmax(-1); emit = (fb_t == 0) & (pred != 0)
                if sample: lps.append((lg / s.temp)[:, 1:].log_softmax(-1).gather(1, (pred - 1).clamp(min=0)[:, None])[:, 0]); ecs.append(ecount.clone()); decs.append(fb_t == 0); ecount = ecount + emit.long()      # lps: which LETTER, given that it speaks (whether to speak is taught separately)
                if sample and s.nogo is not None: lps_no.append(((go.detach() - no) / s.temp)[:, 1:].log_softmax(-1).gather(1, (pred - 1).clamp(min=0)[:, None])[:, 0])
                held = torch.where(emit, pred, held); left = torch.where(emit, torch.full_like(left, HOLD), left)
                said.append(torch.where(emit, pred, torch.zeros_like(pred)))
        s.lp_nogo = torch.stack(lps_no, 1) if (lps and s.nogo is not None) else None
        extra = (torch.stack(lps, 1), torch.stack(ecs, 1), torch.stack(decs, 1), torch.stack(cps, 1) if cps else None) if lps else None                  # sampled run: log-probability of each choice, letters said so far, was it a free choice
        return torch.stack(logits, 1), hl, (torch.stack(att, 1) if s.memory else None), (torch.stack(said, 1) if said else None), extra


def loss_fn(m, convs, tm, dev, look_w=0.3, hide_name=False):
    mel, ear, y, fb, rows = batch(convs, tm, dev)
    hid = []
    if hide_name:                                                          # the spelling of the name is NOT taught: no loss on those letters
        for b, c in enumerate(convs):
            for e, _ in c["look"]: y[b, e] = -100; hid.append((b, e))
    lg, hl, att, _, _ = m(mel, fb)
    w = torch.ones(V, device=dev); w[0] = 0.2
    ce = F.cross_entropy(lg.reshape(-1, V), y.reshape(-1), weight=w, ignore_index=-100);                # (also right for the copy arm: its outputs are log-probabilities, and softmax of those is the same)
    ece = F.cross_entropy(hl.reshape(-1, V), ear.reshape(-1))
    if hide_name and hid:                                                  # but it IS taught that a letter goes here (any letter): only WHICH letter is left to reward
        lpk = lg[[b for b, _ in hid], [e for _, e in hid]].log_softmax(-1); ce = ce - 0.3 * torch.logsumexp(lpk[:, 1:], -1).mean()
    look = torch.zeros((), device=dev)
    if att is not None:                                                    # the "look here" aid: when it must say a letter of the name, attention belongs near where that letter was heard
        b, t, p = rows[:, 0].long(), rows[:, 1].long(), rows[:, 2]
        a = att[b, t]; pos = torch.arange(a.shape[1], device=dev)[None].float()
        lp = a.log_softmax(-1); look = -torch.logsumexp(lp.masked_fill((pos - p[:, None]).abs() > 3, -1e9), -1).mean()
    return ce + 0.5 * ece + look_w * look, ce, look


@torch.no_grad()
def evaluate(m, test, tm, dev, rng, n):
    m.eval(); ok_name = ok_all = 0; sim = 0.0; ex = []
    for i in range(0, n, 50):
        convs = [conversation(nm, rng, tm, rng.random() < 0.3) for nm in test[i:i + 50]]
        mel, _, _, _, _ = batch(convs, tm, dev); _, _, _, said, _ = m(mel, None)
        for b, c in enumerate(convs):
            a, z = c["win"]; txt = "".join(ALPHA[s - 1] for s in said[b, a:z + 2].tolist() if s > 0); want = c["reply"]
            ok_all += txt == want; ok_name += txt.split(" ")[-1:] == want.split(" ")[-1:]
            sim += sum(p == q for p, q in zip(txt, want)) / max(len(want), 1)
            if len(ex) < 4: ex.append((want, txt))
    m.train(); return ok_all / n, ok_name / n, sim / n, ex


def run(arm, steps, bs, lr, dev, quick):
    torch.manual_seed(1); rng = random.Random(5); tm = templates().to("cpu")
    train, test = names(3000, 1), names(400, 2); test = [x for x in test if x not in set(train)][:200]
    m = Brain(arm in ("memory", "pointer"), pointer=(arm == "pointer")).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    print(f"\n=== arm '{arm}': {sum(p.numel() for p in m.parameters()) / 1e3:.0f} k weights, {steps} steps of {bs} conversations, {dev}", flush=True)
    t0 = time.time()
    for it in range(1, steps + 1):
        for gq in opt.param_groups: gq["lr"] = lr * min(1.0, it / 50) * (0.5 + 0.5 * math.cos(math.pi * it / steps))
        convs = [conversation(rng.choice(train), rng, tm, rng.random() < 0.3) for _ in range(bs)]
        loss, ce, look = loss_fn(m, convs, tm, dev)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if it % 25 == 0: print(f"  step {it:5d}  speech-ce {ce.item():.3f}  look {look.item():.3f}  [{(time.time() - t0) / 60:.1f} min]", flush=True)
        if it % max(1, steps // 4) == 0 or it == steps:
            a, nm_, s_, ex = evaluate(m, test, tm, dev, random.Random(9), 50 if it < steps else len(test))
            print(f"  >> unseen names, free-running ({'50' if it < steps else len(test)} conversations): whole answer exact {a:.2f} | name exact {nm_:.2f} | letters right {s_:.2f}", flush=True)
    for want, got in ex: print(f"     should say '{want}'   said '{got}'")
    return a, nm_, s_


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="both", choices=["both", "memory", "none", "pointer"]); ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--quick", action="store_true", help="a smoke test only"); ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(); (torch.set_num_threads(a.threads) if a.threads else None); dev = "cuda" if torch.cuda.is_available() else "cpu"
    steps = a.steps or (40 if a.quick else 700); res = {}
    for arm in (["none", "memory", "pointer"] if a.arm == "both" else [a.arm]): res[arm] = run(arm, steps, a.bs, a.lr, dev, a.quick)
    print("\nRESULT (unseen names, nothing given, it hears only its own letters):")
    for arm, (x, n, s) in res.items(): print(f"  {arm:7s} whole answer exact {x:.2f} | name exact {n:.2f} | letters right {s:.2f}")
