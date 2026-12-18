"""LONG CHAT: N different facts are told, then ONE of them (any position) is asked about.  Facts from data_recall_testbig.pt, this PC's CPU.
python evalout/score_long.py model.pt [model2.pt ...]     (N = 4, 450 cases; paired difference from the first model)"""
import math, random, sys, time
sys.path.insert(0, "."); sys.path.insert(0, "evalout")
import torch, stream as st_

N, CASES = 4, 450
torch.set_num_threads(int(__import__("os").environ.get("CTM_THREADS", "8")))


def run(m, convs, sil):
    ss = [st_.make_stream(t, sil, len(t), st_._Seq(t, i), splice=False) for i, t in enumerate(convs)]
    B = len(ss); T = max(len(x[0]) for x in ss)
    M = torch.stack([torch.cat([x[0], sil.expand(T - len(x[0]), -1)]) for x in ss]); torch.manual_seed(1000)
    said = [[] for _ in range(B)]; fb_c = [st_.NONE] * B; fb_left = [0] * B; prev = [st_.QUIET] * B; x, h = m.zero_state(B, M)
    for t in range(T):
        fbv = torch.tensor([fb_c[b] if fb_left[b] > 0 else st_.NONE for b in range(B)]); fb_left = [v - 1 for v in fb_left]
        x, h = m.step(x, h, M[:, t], fbv)
        for b, c in enumerate(m.speak_logits(x).argmax(1).tolist()):
            if c != st_.QUIET and c != prev[b]: said[b].append((t, chr(c))); fb_c[b], fb_left[b] = c, st_.S
            prev[b] = c
    res = []
    for b in range(B):
        p0, pend, rend, reply, say = ss[b][3][-1]
        res.append(float("".join(c for t_, c in said[b] if pend <= t_ < rend) == reply))
    return res


def main():
    base = None
    for path in sys.argv[1:]:
        ck = torch.load(path, map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
        stride = cfg.get("stride", 1); st_.STRIDE = stride; st_.S = 4 if stride == 1 else max(2, 4 // stride); st_.LATENCY = 24 // stride
        m = st_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); m.begin()
        sil = ((st["floor"] - st["mean"]) / st["std"])[None]; m.silence.copy_(sil[0])
        items = st_.load_items_norm("data_recall_testbig.pt", ["v0"], stride, st)
        pairs = [(items[i], items[i + 1]) for i in range(0, len(items), 2)]
        g = random.Random(11); convs = []; where = []; keys = []
        for i in range(CASES):
            told, asked = pairs[(2 * i) % len(pairs)]; facts = [(told, asked)]
            while len(facts) < N:
                t2, a2 = pairs[g.randrange(len(pairs))]
                if all(a2[2] != a[2] and t2[2] != t[2] for t, a in facts): facts.append((t2, a2))
            pos = g.randrange(N); order = facts[1:]; order.insert(pos, facts[0])
            convs.append([t for t, _ in order] + [asked]); where.append(pos); keys.append((told[2], asked[2]))
        t0 = time.time(); res = []
        with torch.no_grad():
            for c in range(0, CASES, 90): res += run(m, convs[c:c + 90], sil)
        by = " ".join(f"{p + 1}:{sum(r for r, w in zip(res, where) if w == p) / max(1, where.count(p)):.3f}" for p in range(N))
        line = f"LONG {path}: exact {sum(res) / CASES:.4f} | by place of the asked fact (1 = said first) {by}  (n={CASES}, {(time.time() - t0) / 60:.1f} min)"
        if base is None: base = res
        else:
            d = [a - b for a, b in zip(res, base)]; mu = sum(d) / CASES; grp = {}
            for i, v in enumerate(d): grp.setdefault(keys[i], []).append(v - mu)
            line += f"  | vs {sys.argv[1]}: {mu:+.4f} +- {math.sqrt(sum(sum(v) ** 2 for v in grp.values())) / CASES:.4f}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
