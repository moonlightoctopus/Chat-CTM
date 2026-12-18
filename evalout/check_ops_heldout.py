"""python evalout/check_ops_heldout.py model.pt [dataset ...] : how well can the OPERAND head of a model read the two numbers of a question, on practised vs NEVER-practised combinations?
teacher-forced forward on real streams (CPU), head read in the quiet moments before the answer exactly like in training.  Tells whether held-out arithmetic fails because the numbers are not
perceived (head wrong on held-out) or because the chain does not use them (head right, chain wrong)."""
import os, sys, json, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import stream
torch.set_num_threads(6); torch.manual_seed(0); random.seed(0)
path = sys.argv[1]; sets = [a for a in sys.argv[2:] if not a.startswith("--")] or ["data_mathh.pt", "data_mathu.pt"]
ck = torch.load(path, map_location="cpu"); cfg = dict(ck["cfg"], spont=0.0); assert cfg.get("pipe_ops"), "this model has no operand head"
stream.STRIDE = 2; stream.S = 2; stream.LATENCY = 12; stream.GAP_SCALE = 1.0
stream.OPS_MAP.update(json.load(open("cot_map_t3r_ops.json"))); stream.OPS_SHORT = "--short" in sys.argv                    # --short: read only the 6 quiet moments before the answer (how the T line was trained)
m = stream.build(cfg); m.load_state_dict(ck["model"]); m.train()
class A: aux_span = "full"
for name in sets:
    items, st = stream.load_items(name, ["v0"], 2); sil = ((st["floor"] - st["mean"]) / st["std"])[None]
    ra = rb = rab = n = 0; split = {}
    NW = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    def rough_kind(say): return "minus" if any(w in say.split() for w in ("minus", "take", "away", "less", "subtract")) else "double" if any(w in say.split() for w in ("double", "twice")) else "sum2"
    for rep in range(4):
        random.seed(rep); torch.manual_seed(rep); M, FB, TG, wins = stream.batch(items, sil, 16, 3, 0.0); k = (-M.shape[1]) % 32
        if k: M = torch.cat([M, sil[None].expand(M.shape[0], k, -1)], 1); FB = torch.cat([FB, torch.full((M.shape[0], k), stream.NONE, dtype=FB.dtype)], 1)
        with torch.no_grad(): m(M, FB)
        ib, it_, ia, ibb = stream._ops_rows(wins, M.shape[1], A()); o = m._ops.float()[ib, it_]
        # one verdict per exchange: majority over its moments (average the logits of the exchange's rows)
        key = {}
        for r, (b, t) in enumerate(zip(ib.tolist(), it_.tolist())): key.setdefault((b, int(ia[r]), int(ibb[r]), (t // 400)), []).append(r)
        say_of = {}
        for b, ws in enumerate(wins):
            for (p0, pend, rend, reply, say) in ws: say_of[(b, pend // 400)] = say
        for (b, ta, tb, tt), rows in key.items():
            lg = o[rows].mean(0); pa, pb = int(lg[:21].argmax()), int(lg[21:].argmax()); ra += pa == ta; rb += pb == tb; rab += (pa == ta and pb == tb); n += 1
            say = say_of.get((b, tt), ""); k = rough_kind(say); words = [w for w in say.split() if w in NW]
            order = "a first" if (len(words) >= 2 and words[0] == NW[ta]) else "a last" if (len(words) >= 2 and words[-1] == NW[ta]) else "?"
            for kk in (k, order): split.setdefault(kk, [0, 0, 0, 0]); sp = split[kk]; sp[0] += 1; sp[1] += pa == ta; sp[2] += pb == tb; sp[3] += (pa == ta and pb == tb)
    print(f"{name:14s} exchanges {n:4d} | first number right {ra / n:.3f} | second number right {rb / n:.3f} | BOTH right {rab / n:.3f}", flush=True)
    for kk, sp in sorted(split.items()): print(f"      {kk:8s} n {sp[0]:3d}: first number {sp[1] / sp[0]:.2f}  second {sp[2] / sp[0]:.2f}  both {sp[3] / sp[0]:.2f}", flush=True)
