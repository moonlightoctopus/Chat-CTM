"""episode_mini.py - test bed (2026-12-13, BRAIN.md "episodes"): two facts are told, one is asked about.
python episode_mini.py frame|episode|cue|match SEED [steps]

frame    the memory as ChatCTM has it: every stored moment of sound stands alone (content + how far into its sentence).
episode  HIPPOCAMPAL INDEX: every stored moment is ALSO findable by what the WHOLE sentence it came from contained (strongest features over that sentence),
         so a cue ("cup") can pick the sentence, wherever in it the wanted word stands.
cue      episode + PATTERN COMPLETION: the pattern of the sentence just heard (the question) itself calls up the stored sentences that resemble it,
         without the speaker having to learn what to ask for.
match    like cue, but the matching is BUILT IN (CA3-like overlap): how much the two sentence patterns share once what all sentences have in common is
         taken away (dentate-gyrus-like separation); only its strength is learned.
Facts come in both orders: key first ("the cup is kela") and value first ("kela has the cup" - "who has the cup").  Values are made-up words, unseen at test.
Score = free-running exact answer (the value).  A model that finds a value but cannot tell which sentence it belongs to gets about half."""
import math, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
import recall_isolated as R

KEYS = ["cup", "hat", "box", "pen", "key", "bag"]
NT = 6                                                                        # turns a conversation can hold


def fact(key, val, kind):                                                     # (heard, question, where the value starts in the heard sentence)
    if kind == "kv": return "the " + key + " is " + val, "what is the " + key, len("the " + key + " is ")
    return val + " has the " + key, "who has the " + key, 0


def conversation(names, rng, tm):
    keys = rng.sample(KEYS, 2); vals = rng.sample(names, 2); kinds = [rng.choice(("kv", "vk")) for _ in range(2)]
    facts = [fact(k, v, t) for k, v, t in zip(keys, vals, kinds)]; a = rng.randrange(2)
    turns = [(facts[0][0], "okay"), (facts[1][0], "okay"), (facts[a][1], vals[a])]
    t = rng.randint(6, 12); segs, ear, y, fb, look, told = [], [], {}, {}, [], []
    for k, (prompt, reply) in enumerate(turns):
        mel, lab, cen = R.render(prompt, rng, tm); segs.append((t, mel)); ear.append((t, lab))
        if k < 2: told.append([t + c for c in cen])
        t += len(lab); r0 = t + R.LAT
        for i, ch in enumerate(reply):
            e = r0 + R.CAD * i; y[e] = R.sid(ch)
            for j in range(1, R.HOLD + 1): fb[e + j] = R.sid(ch)
            if k == 2: look.append((e, told[a][facts[a][2] + i]))
        win = (r0, r0 + R.CAD * len(reply)); t = r0 + R.CAD * len(reply) + rng.randint(4, 8)
    return dict(T=t + 8, segs=segs, ear=ear, y=y, fb=fb, look=look, win=win, reply=vals[a], other=vals[1 - a], kind=kinds[a], first=a == 0)


class Brain(nn.Module):
    def __init__(s, episode, cue=False, match=False, d=64, h=128, dh=48):
        super().__init__(); s.episode, s.cue, s.match, s.dh = episode, cue, match, dh
        s.conv = nn.Conv1d(R.NM, d, 5); s.ear = nn.GRU(d, d, batch_first=True); s.hear = nn.Linear(d, R.V)
        s.fbe = nn.Embedding(R.V, 16); s.cell = nn.GRUCell(d + 16 + 1 + dh, h); s.out = nn.Linear(h, R.V)
        s.q = nn.Linear(h, dh); s.k = nn.Linear(d, dh); s.v = nn.Linear(d, dh); s.pos = nn.Linear(2 * R.NPOS, dh, bias=False)
        if episode:
            s.ep = nn.Linear(d, dh); s.eq = nn.Linear(h, dh)
        if cue: s.cq = nn.Linear(dh, dh)
        if match: s.gain = nn.Parameter(torch.tensor(3.0))
        s.register_buffer("per", 2.0 ** (torch.arange(R.NPOS).float() / 2 + 1))

    def forward(s, mel, fb_given=None):
        B, T, _ = mel.shape; dev = mel.device
        g = torch.tanh(s.conv(F.pad(mel.transpose(1, 2), (4, 0)))).transpose(1, 2); g, _ = s.ear(g); hl = s.hear(g)
        sound = F.max_pool1d(F.pad((mel.mean(-1) > 0.07).float()[:, None], (3, 0)), 4, 1)[:, 0] > 0
        idx = torch.arange(T)[None].expand(B, T); new = sound & ~F.pad(sound, (1, 0))[:, :T]
        clock = (idx - torch.cummax(torch.where(new, idx, torch.full_like(idx, -1)), 1)[0]).float()
        ph = clock[..., None] * 2 * math.pi / s.per
        K = s.k(g) + s.pos(torch.cat([ph.sin(), ph.cos()], -1)); Vv = s.v(g)
        if s.episode: E = torch.tanh(s.ep(g))
        h = g.new_zeros(B, s.cell.hidden_size); turn = torch.zeros(B, T, dtype=torch.long)
        runs = torch.zeros(B, dtype=torch.long); quiet = torch.full((B,), 99); cur = torch.zeros_like(runs)
        since = torch.full((B,), 16.0); held = torch.zeros_like(runs); left = torch.zeros_like(runs)
        if s.episode: index = [g.new_full((B, s.dh), -1.0) for _ in range(NT)]                   # one "episode pattern" per turn, built up as the sentence is heard
        logits, att, said = [], [], []
        for t in range(T):
            if fb_given is None: fb_t = torch.where(left > 0, held, torch.zeros_like(held)); left = (left - 1).clamp(min=0)
            else: fb_t = fb_given[:, t]
            active = fb_t != 0
            runs = runs + (active & (quiet >= 8)).long(); quiet = torch.where(active, torch.zeros_like(quiet), quiet + 1)
            turn[:, t] = runs.clamp(max=NT - 1); cur = torch.where(sound[:, t], torch.maximum(cur, runs), cur)
            since = torch.where(sound[:, t], torch.zeros_like(since), (since + 1).clamp(max=16))
            x = [g[:, t], s.fbe(fb_t), (since / 16)[:, None]]
            ok = sound[:, :t + 1] & (turn[:, :t + 1] < cur[:, None])                              # only sound of EARLIER turns: their episode patterns are complete
            sc = (K[:, :t + 1] * s.q(h)[:, None]).sum(-1) / math.sqrt(s.dh)
            if s.episode:
                for n in range(int(turn[:, t].min()), int(turn[:, t].max()) + 1):
                    m = (sound[:, t] & (turn[:, t] == n))[:, None]
                    index[n] = torch.where(m, torch.maximum(index[n], E[:, t]), index[n])
                stack = torch.stack(index, 1); ask = s.eq(h)
                if s.cue: ask = ask + s.cq(stack[torch.arange(B), cur.clamp(max=NT - 1)])                      # the sentence heard last is the cue
                per_turn = (stack * ask[:, None]).sum(-1) / math.sqrt(s.dh)                           # (B,NT): how well each stored sentence matches the cue
                if s.match:
                    heard = (torch.arange(NT)[None] <= cur[:, None]).float(); mu = (stack * heard[..., None]).sum(1) / heard.sum(1, keepdim=True).clamp(min=1)
                    last = stack[torch.arange(B), cur.clamp(max=NT - 1)]
                    per_turn = per_turn + s.gain * F.cosine_similarity((last - mu)[:, None], stack - mu[:, None], dim=-1)
                sc = sc + per_turn.gather(1, turn[:, :t + 1].clone())
            sc = sc.masked_fill(~ok, -1e9); w = sc.softmax(-1) * ok.any(-1, keepdim=True)
            x.append((w[..., None] * Vv[:, :t + 1]).sum(1)); att.append(F.pad(sc, (0, T - t - 1), value=-1e9))
            h = s.cell(torch.cat(x, -1), h); lg = s.out(h); logits.append(lg)
            if fb_given is None:
                pred = lg.argmax(-1); emit = (fb_t == 0) & (pred != 0)
                held = torch.where(emit, pred, held); left = torch.where(emit, torch.full_like(left, R.HOLD), left)
                said.append(torch.where(emit, pred, torch.zeros_like(pred)))
        return torch.stack(logits, 1), hl, torch.stack(att, 1), (torch.stack(said, 1) if said else None)


@torch.no_grad()
def evaluate(m, test, tm, n):
    m.eval(); rng = random.Random(9); got = {}
    for i in range(0, n, 50):
        convs = [conversation(test, rng, tm) for _ in range(50)]
        mel = R.batch(convs, tm, "cpu")[0]; said = m(mel)[3]
        for b, c in enumerate(convs):
            a, z = c["win"]; txt = "".join(R.ALPHA[s - 1] for s in said[b, a:z + 2].tolist() if s > 0); ok = txt == c["reply"]
            for key in ("all", c["kind"], "told first" if c["first"] else "told last"): got.setdefault(key, []).append(ok)
            got.setdefault("said the OTHER fact", []).append(txt == c["other"])
    m.train(); return " | ".join(f"{k} {sum(v) / len(v):.3f}" for k, v in sorted(got.items()))


def main():
    arm, seed = sys.argv[1], int(sys.argv[2]); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 900
    torch.set_num_threads(4); torch.manual_seed(1 + seed); rng = random.Random(5 + seed); tm = R.templates()
    train, test = R.names(3000, 1), R.names(400, 2); test = [x for x in test if x not in set(train)][:200]
    m = Brain(arm in ("episode", "cue", "match"), arm == "cue", arm == "match"); opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4); t0 = time.time()
    for it in range(1, steps + 1):
        for g in opt.param_groups: g["lr"] = 3e-3 * min(1.0, it / 50) * (0.5 + 0.5 * math.cos(math.pi * it / steps))
        convs = [conversation(train, rng, tm) for _ in range(32)]
        mel, ear, y, fb, rows = R.batch(convs, tm, "cpu")
        lg, hl, att, _ = m(mel, fb)
        w = torch.ones(R.V); w[0] = 0.2
        ce = F.cross_entropy(lg.reshape(-1, R.V), y.reshape(-1), weight=w); ece = F.cross_entropy(hl.reshape(-1, R.V), ear.reshape(-1))
        b, t, p = rows[:, 0].long(), rows[:, 1].long(), rows[:, 2]; a = att[b, t]; pos = torch.arange(a.shape[1])[None].float()
        look = -torch.logsumexp(a.log_softmax(-1).masked_fill((pos - p[:, None]).abs() > 3, -1e9), -1).mean()
        loss = ce + 0.5 * ece + 0.3 * look
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if it % 25 == 0: print(f"  step {it:4d} ce {ce.item():.3f} ear {ece.item():.3f} look {look.item():.3f} [{(time.time() - t0) / 60:.1f} min]", flush=True)
        if it % max(1, steps // 6) == 0 or it == steps: print(f">> {arm} seed {seed} step {it}: {evaluate(m, test, tm, 200)}", flush=True)


if __name__ == "__main__":
    main()
