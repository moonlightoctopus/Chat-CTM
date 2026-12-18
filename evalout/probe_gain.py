"""Does a stronger (or weaker) 'which sentence' cue change which memory is chosen?  Weights of the sentence cue times k, no training.
usage: probe_gain.py model seed pairs k1 k2 ..."""
import sys, random, copy, collections
sys.path.insert(0, ".")
import torch, chat_fast as C
path, seed, N, ks = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [float(x) for x in sys.argv[4:]]
g = random.Random(seed); COL = "red blue green yellow black white pink brown".split(); TH = "ball cup hat box bag book car bed chair door key shoe kite drum lamp sock".split()
P = [(g.sample(TH, 2), g.sample(COL, 2)) for _ in range(N)]
torch.manual_seed(0); chat = C.Chat(path, None, False); L = chat.m.listen
import os; PFX = tuple(os.environ.get("GAIN_PARAMS", "rc_ep_q,rc_ep_cue,rc_ep_gain").split(",")); W = [p for n, p in L.named_parameters() if n.startswith(PFX)]; W0 = [p.detach().clone() for p in W]
for k in ks:
    with torch.no_grad():
        for p, p0 in zip(W, W0): p.copy_(p0 * k)
    res = collections.Counter()
    for i, ((x, y), (c, d)) in enumerate(P):
        chat.r = C.Runner(chat.m, chat.sil, chat.r.S); torch.manual_seed(100 + i)
        chat.ask(f"The {x} is {c}."); chat.ask(f"The {y} is {d}."); r = chat.r
        snap = copy.deepcopy((r.state, r.logits, r.fb_c, r.fb_left, r.prev, r.quiet, r.moments))
        for which, thing, mine, theirs in (("first", x, c, d), ("second", y, d, c)):
            r.state, r.logits, r.fb_c, r.fb_left, r.prev, r.quiet, r.moments = copy.deepcopy(snap); torch.manual_seed(7000 + i)
            out, _ = chat.ask(f"What color is the {thing}?"); w = out.split()
            res[which] += out == f"the {thing} is {mine}"; res[which + "_o"] += bool(w) and w[-1] == theirs
    print(f"{path} seed {seed}: cue x {k:g}: first {res['first']}/{N} (other's {res['first_o']}) | second {res['second']}/{N} (other's {res['second_o']}) | total {res['first'] + res['second']}/{2 * N}", flush=True)
chat.close()
