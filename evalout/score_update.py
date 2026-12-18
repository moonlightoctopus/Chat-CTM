"""CHANGED FACTS (never practised): a fact is told, then told again with a different value ('my hat is blue' ... 'my hat is red'), then asked.  The NEWER value is right.
python evalout/score_update.py model.pt [model2.pt ...]     (450 cases from data_recall_testbig.pt, this PC's CPU)"""
import random, sys, time
sys.path.insert(0, "."); sys.path.insert(0, "evalout")
import torch, stream as st_

CASES = 450
torch.set_num_threads(int(__import__("os").environ.get("CTM_THREADS", "6")))


def said_in(m, convs, sil):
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
    return ["".join(c for t_, c in said[b] if ss[b][3][-1][1] <= t_ < ss[b][3][-1][2]) for b in range(B)]


def main():
    for path in sys.argv[1:]:
        ck = torch.load(path, map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
        stride = cfg.get("stride", 1); st_.STRIDE = stride; st_.S = 4 if stride == 1 else max(2, 4 // stride); st_.LATENCY = 24 // stride
        m = st_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); m.begin()
        sil = ((st["floor"] - st["mean"]) / st["std"])[None]; m.silence.copy_(sil[0])
        items = st_.load_items_norm("data_recall_testbig.pt", ["v0"], stride, st)
        pairs = [(items[i], items[i + 1]) for i in range(0, len(items), 2)]
        byq = {}
        for p in pairs: byq.setdefault(p[1][2], []).append(p)
        g = random.Random(5); order = pairs[:]; g.shuffle(order); convs = []; new = []; old = []
        for told2, asked2 in order:
            others = [p for p in byq[asked2[2]] if p[1][1] != asked2[1]]
            if not others: continue
            told1, asked1 = others[g.randrange(len(others))]
            convs.append([told1, told2, asked2]); new.append(asked2[1]); old.append(asked1[1])
            if len(convs) == CASES: break
        t0 = time.time(); got = []
        with torch.no_grad():
            for c in range(0, len(convs), 90): got += said_in(m, convs[c:c + 90], sil)
        n = len(got); a = sum(x == y for x, y in zip(got, new)) / n; b = sum(x == y for x, y in zip(got, old)) / n
        print(f"UPDATE {path}: newer value {a:.3f} | outdated value {b:.3f} | something else {1 - a - b:.3f}  (n={n}, {(time.time() - t0) / 60:.1f} min)  e.g. {list(zip(got, new, old))[:3]}", flush=True)


if __name__ == "__main__":
    main()
