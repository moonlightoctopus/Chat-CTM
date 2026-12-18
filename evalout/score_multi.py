"""Two facts are told, then one of them is asked about (the fact asked for comes first or second).  Same cases as data_recall_testbig.pt, this PC's CPU.
python evalout/score_multi.py model.pt [model2.pt ...]"""
import math, random, sys, time
sys.path.insert(0, ".")
import torch, stream as st_

torch.set_num_threads(int(__import__("os").environ.get("CTM_THREADS", "8")))


def run(m, triples, sil):
    ss = [st_.make_stream(t, sil, 3, st_._Seq(t, i), splice=False) for i, t in enumerate(triples)]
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
        g = random.Random(7); triples = []; first = []
        for i, (told, asked) in enumerate(pairs):
            while True:
                t2, a2 = pairs[g.randrange(len(pairs))]
                if a2[2] != asked[2] and t2[2] != told[2]: break
            f = g.random() < 0.5; first.append(f); triples.append([told, t2, asked] if f else [t2, told, asked])
        t0 = time.time(); res = []
        with torch.no_grad():
            for c in range(0, len(triples), 150): res += run(m, triples[c:c + 150], sil)
        n = len(res)
        line = f"SCORE2 {path}: exact {sum(res) / n:.4f} | asked fact told first {sum(r for r, f in zip(res, first) if f) / max(1, sum(first)):.3f}, told last {sum(r for r, f in zip(res, first) if not f) / max(1, n - sum(first)):.3f}  (n={n}, {(time.time() - t0) / 60:.1f} min)"
        if base is None: base = res
        else:
            d = [a - b for a, b in zip(res, base)]; mu = sum(d) / n; grp = {}
            for i, x in enumerate(d): grp.setdefault((pairs[i][0][2], pairs[i][1][2]), []).append(x - mu)
            line += f"  | vs {sys.argv[1]}: {mu:+.4f} +- {math.sqrt(sum(sum(v) ** 2 for v in grp.values())) / n:.4f}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
