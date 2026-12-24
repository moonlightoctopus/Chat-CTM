"""learn_ratings.py - let the model learn from YOUR scores (-10..10) kept by chat_fast.py in ratings/<model>.jsonl.

    python learn_ratings.py pilot/nUc3.pt [ratings.jsonl] [--lr 3e-4] [--rounds 3] [--keep 1e-3] [--out pilot/nUc3_r.pt]

For every rated reply it replays the question (the Piper voice makes the sound again), lets the model say the same reply again on its own, and nudges the
moments where each letter was CHOSEN: up when your score is positive, down when negative, in proportion to score/10 (REINFORCE with your score as the
reward; a score is outside the model, so it cannot be gamed).  Only the speech area, its memory look and the mouth change (as in --rl_only), and every
step pulls the weights a little back to the start (--keep), so a few scores cannot wipe what it knows.  A reply it can no longer reproduce is skipped.
Needs the Piper voice (same as chat_fast.py).  Report: the probability it gives its own reply letters before and after, per rated reply."""
import sys, os, json, torch, torch.nn.functional as F
import chat_fast as cf
from chat_fast import NONE, QUIET


def arg(name, default, cast=float):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def replay(chat, question, history=(), seed=0):
    """say the reply again, moment by moment, keeping what was heard (M), the echo it heard (FB) and where each letter started (onsets).
    The turns before it are lived through first, exactly as in the chat, so it has the same context."""
    m, sil = chat.m, chat.sil
    r = chat.r = cf.Runner(m, sil, chat.r.S); r.parallel = False
    for h in history: chat.ask(h[0], h[2] if len(h) > 2 else None)
    torch.manual_seed(seed)
    mel = chat.pool(chat.voice.mel(question, chat.st))
    frames = torch.cat([r.noise(max(2, cf.GAP // chat.stride)), mel, r.noise(6)])
    M, FB, ons, letters, said = [], [], [], [], ""
    def tick(f):
        fb = r.fb_c if r.fb_left > 0 else NONE
        M.append(f); FB.append(fb); l = r.tick(f); return l
    for f in frames: tick(f)
    letter = r.decide(); started = False; steps = 0; t0 = len(M)
    while True:
        if letter: said += letter; started = True; ons.append(len(M) - 1); letters.append(ord(letter))
        if (started and r.quiet > cf.STOP // chat.stride) or (not started and steps > (chat.LAT + 60) // chat.stride) or steps > 700: break
        letter = tick(r.noise(1)[0]); steps += 1
    return torch.stack(M), torch.tensor(FB), ons, letters, said


def logp(m, M, FB, ons, letters):
    out = m(M[None], FB[None])[0][0].float()
    lp = F.log_softmax(out[..., :256], -1)
    return lp[ons, letters]                                   # one value per letter that was chosen


def main():
    path = sys.argv[1]; rf = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else os.path.join(cf.RATINGS, os.path.splitext(os.path.basename(path))[0] + ".jsonl")
    lr, rounds, keep = arg("--lr", 3e-4), arg("--rounds", 3, int), arg("--keep", 1e-3)
    out = arg("--out", os.path.splitext(path)[0] + "_r.pt", str)
    recs = {}
    for line in open(rf, encoding="utf-8"):                    # the newest score for a (question, reply) wins
        d = json.loads(line); recs[(d["you"], d["reply"], json.dumps(d.get("history", [])), d.get("seed", 0))] = d["score"]
    print(f"{len(recs)} rated replies in {rf}", flush=True)
    chat = cf.Chat(path, None, False); m = chat.m; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    names = [n for n, _ in m.named_parameters() if n.split(".")[0] in ("motor", "motor_in", "motor_fb", "motor_out", "listen", "mouth", "inner")]
    params = [p for n, p in m.named_parameters() if n in names]; p0 = [p.detach().clone() for p in params]
    for n, p in m.named_parameters(): p.requires_grad_(n in names)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    with torch.no_grad():
        data = []
        for (q, rep, hj, sd), sc in recs.items():
            M, FB, ons, letters, said = replay(chat, q, json.loads(hj), sd)
            if said.strip() != rep.strip(): print(f"  skipped (it would now say {said!r}, not {rep!r})", flush=True); continue
            data.append((q, rep, sc, M, FB, ons, letters))
        m.eval(); before = [float(logp(m, d[3], d[4], d[5], d[6]).exp().mean()) for d in data]
    print(f"{len(data)} replies can be replayed", flush=True)
    for rd in range(rounds):
        m.train()
        for q, rep, sc, M, FB, ons, letters in data:
            if sc == 0: continue
            loss = -(sc / 10.0) * logp(m, M, FB, ons, letters).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            with torch.no_grad():
                for p, q0 in zip(params, p0): p.add_(q0 - p, alpha=keep)
        print(f"  round {rd + 1} done", flush=True)
    m.eval()
    with torch.no_grad(): after = [float(logp(m, d[3], d[4], d[5], d[6]).exp().mean()) for d in data]
    for d, b, a in zip(data, before, after): print(f"  score {d[2]:+d}  p(letters) {b:.3f} -> {a:.3f}  {d[0]!r} -> {d[1]!r}", flush=True)
    ck = torch.load(path, map_location="cpu"); ck["model"] = {k: v for k, v in m.state_dict().items()}; torch.save(ck, out); print("saved", out)
    chat.close()


if __name__ == "__main__":
    main()
