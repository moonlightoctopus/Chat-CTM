"""arousal_mini.py - test bed (2026-12-13, BRAIN.md "emotions"): does SURPRISE (arousal) help the memory miniature learn?  python arousal_mini.py W SEED [steps]
W = how strongly a conversation it got badly wrong is weighted up (0 = control).  Same formula as stream.py --surprise_w: factor = max(.3, 1 + W*(min(err/usual, 4) - 1)).
Uses recall_isolated.py unchanged otherwise; score = whole answers exact on unseen names, free-running."""
import math, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
import recall_isolated as R

W, SEED = float(sys.argv[1]), int(sys.argv[2]); STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 500
torch.set_num_threads(3); torch.manual_seed(1 + SEED); rng = random.Random(5 + SEED); tm = R.templates(); dev = "cpu"
train, test = R.names(3000, 1), R.names(400, 2); test = [x for x in test if x not in set(train)][:200]
m = R.Brain(True); opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4); usual = None; t0 = time.time(); hi = []
for it in range(1, STEPS + 1):
    for g in opt.param_groups: g["lr"] = 3e-3 * min(1.0, it / 50) * (0.5 + 0.5 * math.cos(math.pi * it / STEPS))
    convs = [R.conversation(rng.choice(train), rng, tm, rng.random() < 0.3) for _ in range(32)]
    mel, ear, y, fb, rows = R.batch(convs, tm, dev)
    lg, hl, att, _, _ = m(mel, fb)
    w = torch.ones(R.V); w[0] = 0.2
    each = F.cross_entropy(lg.transpose(1, 2), y, weight=w, reduction="none")                      # (B,T)
    den = w[y].sum(1); err = each.sum(1) / den                                                    # one error per conversation
    usual = err.mean().item() if usual is None else 0.95 * usual + 0.05 * err.mean().item()
    fac = (1 + W * ((err.detach() / usual).clamp(max=4.0) - 1)).clamp(min=0.3)
    if len(sys.argv) > 4: fac = fac / fac.mean()      # 'norm': the factors only SHARE OUT the learning, their average stays 1
    hi.append(fac.mean().item())
    ce = (fac * each.sum(1)).sum() / den.sum()
    ece = F.cross_entropy(hl.reshape(-1, R.V), ear.reshape(-1))
    b, t, p = rows[:, 0].long(), rows[:, 1].long(), rows[:, 2]; a = att[b, t]; pos = torch.arange(a.shape[1])[None].float()
    look = -torch.logsumexp(a.log_softmax(-1).masked_fill((pos - p[:, None]).abs() > 3, -1e9), -1).mean()
    loss = ce + 0.5 * ece + 0.3 * look
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if it % 100 == 0:
        ex, nm, sim, _ = R.evaluate(m, test, tm, dev, random.Random(9), 200)
        print(f"W {W} seed {SEED} step {it}: whole answer exact {ex:.3f} | name exact {nm:.3f} | letters right {sim:.3f} | ce {ce.item():.3f} | mean factor {sum(hi[-100:]) / 100:.2f} [{(time.time() - t0) / 60:.1f} min]", flush=True)
