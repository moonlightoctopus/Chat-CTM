p = "stream.py"; b = open(p, "rb").read(); nl = "\r\n" if b"\r\n" in b else "\n"; s = b.decode("utf8").replace("\r\n", "\n")
def rep(a, new):
    global s; assert s.count(a) == 1, a[:60]; s = s.replace(a, new)

# 1. the reward update: several tries per question, memory conversations, good/no or shuffled verdicts
i = s.index("    B = a.rl_bs; ss = [make_stream(items, sil[0].cpu()[None], a.k, random, splice=False")
j = s.index("    T = max(len(x[0]) for x in ss); w0 = ss[0][0].shape[1]", i)
rep(s[i:j], '''    B = a.rl_bs; K = max(1, a.rl_tries); Q = max(1, B // K); B = Q * K           # Q questions, each tried K times
    if a.rl_memory:                                                             # conversations with earlier turns (two facts, a changed fact): where it has the skill but often misses
        p_was = RECALL["p"]; RECALL["p"] = 1.0
    ss = [make_stream(items, sil[0].cpu()[None], a.k, random, splice=bool(a.rl_memory), eyes=(dict(items=[], p=0.0) if EYES else None)) for _ in range(Q)]
    if a.rl_memory: RECALL["p"] = p_was
    ss = [x for x in ss for _ in range(K)]                                      # the same sound K times: what differs between the tries is only what it chose to say
''')
i = s.index("    rewards, exch = [], []\n    for b in range(B):\n        for (p0, pend, rend, reply, say) in wins[b]:")
j = s.index("    m.train()\n    with torch.autocast(device_type=dev, dtype=amp_dtype", i)
rep(s[i:j], '''    rewards, exch, keys = [], [], []
    for b in range(B):
        for n_, (p0, pend, rend, reply, say) in enumerate(wins[b]):
            if a.rl_memory and reply == "okay": continue                        # being told something is not a question
            got = "".join(c for t_, c in said[b] if pend <= t_ < rend); right = got == reply
            r = (1.0 if right else 0.0) if a.rl_reward != "graded" else difflib.SequenceMatcher(None, got, reply).ratio() + (1.0 if right else 0.0)
            rewards.append(r); exch.append((b, pend, rend, right)); keys.append((b // K, n_))
    if a.rl_reward == "shuffled":                                              # CONTROL: the same verdicts handed out at random - a reward that carries no information
        perm = random.sample(range(len(rewards)), len(rewards)); rewards = [rewards[i] for i in perm]
    R = torch.tensor(rewards)
    if K > 1:                                                                  # better or worse than the OTHER tries at this same question (a songbird's prediction error)
        groups = {}
        for i, k_ in enumerate(keys): groups.setdefault(k_, []).append(i)
        adv = torch.zeros_like(R); mixed = 0
        for g_ in groups.values():
            tot = R[g_].sum(); adv[g_] = R[g_] - (tot - R[g_]) / max(1, len(g_) - 1); mixed += int(bool((R[g_] != R[g_][0]).any()))
        rl_update.mixed = mixed / max(1, len(groups))
    else: adv = (R - R.mean()) / (R.std() + 0.1); rl_update.mixed = 1.0
''')

# 2. the loop: reward only, with the hearing and core left as they are
rep('''        for g in opt.param_groups: g["lr"] = a.lr * min(1, it / 50) * dec * g.get("mult", 1.0)
        prof = None''', '''        for g in opt.param_groups: g["lr"] = a.lr * min(1, it / 50) * dec * g.get("mult", 1.0) * (a.rl_lr_mult if a.rl_only else 1.0)
        if a.rl_only:                                                       # NO practice with answers: it speaks, hears only right or wrong, and adjusts
            rmean, rexact = rl_update(m, items, sil, dev, a, opt, scaler, (torch.float16 if a.amp16 else torch.bfloat16), ema, params, it); m.train()
            if a.keep > 0:
                if it0_keep is None:
                    nk_ = [(p_, w_) for (n_, p_), w_ in zip(m.named_parameters(), w0_) if p_.requires_grad and not isfast_(n_)]; it0_keep = ([p_ for p_, _ in nk_], [w_ for _, w_ in nk_])
                with torch.no_grad(): torch._foreach_lerp_(it0_keep[0], it0_keep[1], min(1.0, a.keep * opt.param_groups[0]["lr"] / a.lr))
            rl_seen = rl_seen if it > 1 else [0.0, 0.0, 0.0, 0]; rl_seen = [rl_seen[0] + rmean, rl_seen[1] + rexact, rl_seen[2] + rl_update.mixed, rl_seen[3] + 1]
            if it == 1 or it % 20 == 0:
                print(f"RL update {it:5d}: right {rl_seen[1] / rl_seen[3]:.3f} | questions where the tries differed {rl_seen[2] / rl_seen[3]:.3f} | reward mode {a.rl_reward} [{(time.monotonic() - t0) / 60:.1f} min]", flush=True); rl_seen = [0.0, 0.0, 0.0, 0]
            continue
        prof = None''')
rep('''    while time.monotonic() - t0 < a.minutes * 60:
        if a.autosave_min > 0 and not a.bench and time.monotonic() >= next_auto:
            next_auto = time.monotonic() + a.autosave_min * 60
            try: torch.save(dict(sig=sig, model=m.state_dict(), opt=opt.state_dict()''', '''    if a.rl_only:                                                           # reward changes what it CHOOSES to say: only the speech area, its memory look and the mouth learn
        train_ = ("motor", "listen.", "mouth")
        for n_, p_ in m.named_parameters(): p_.requires_grad_(n_.startswith(train_))
        print(f"REWARD ONLY: {sum(p_.requires_grad for p_ in m.parameters())} of {len(params)} tensors learn (speech area, memory look, mouth); mode {a.rl_reward}, {a.rl_tries} tries per question", flush=True)
        rl_seen = [0.0, 0.0, 0.0, 0]
    while time.monotonic() - t0 < a.minutes * 60:
        if a.autosave_min > 0 and not a.bench and time.monotonic() >= next_auto:
            next_auto = time.monotonic() + a.autosave_min * 60
            try: torch.save(dict(sig=sig, model=m.state_dict(), opt=opt.state_dict()''')

# 3. the options
rep('ap.add_argument("--recall_update_mix"', 'ap.add_argument("--rl_only", action="store_true", help="learn ONLY from reward on its own free-running replies (no practice with answers); only the speech area, memory look and mouth change"); ap.add_argument("--rl_tries", type=int, default=1, help="each question is tried this many times; a try is compared with the other tries at it"); ap.add_argument("--rl_reward", default="graded", choices=["graded", "good_no", "shuffled"], help="graded: closeness to the right reply; good_no: 1 right, 0 wrong; shuffled: good_no verdicts handed out at random (control)"); ap.add_argument("--rl_memory", action="store_true", help="reward practice on conversations that need earlier turns"); ap.add_argument("--rl_lr_mult", type=float, default=1.0, help="with --rl_only: learning rate times this"); ap.add_argument("--recall_update_mix"')
open(p, "wb").write(s.replace("\n", nl).encode("utf8"))
print("applied")
