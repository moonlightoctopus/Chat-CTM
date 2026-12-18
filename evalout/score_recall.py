"""Score saved models on a recall test on this PC's CPU:  python evalout/score_recall.py data_recall_testbig.pt model.pt [model2.pt ...]
Same scoring as the RECALL line of stream.py (free-running, exact answer).  Reports the standard error, and for several models the paired difference from the first."""
import math, sys, time, difflib
sys.path.insert(0, ".")
import torch, stream as st_

torch.set_num_threads(int(__import__("os").environ.get("SCORE_THREADS", "8")))


def run(m, items, sil):
    ss = [st_.make_stream(items, sil, 2, st_._Seq(items[i:i + 2], i), splice=False) for i in range(0, len(items), 2)]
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
        for (p0, pend, rend, reply, say) in ss[b][3]:
            if reply == "okay": continue
            got = "".join(c for t_, c in said[b] if pend <= t_ < rend); res.append((float(got == reply), difflib.SequenceMatcher(None, got, reply).ratio()))
    return res


def main():
    data, models = sys.argv[1], sys.argv[2:]
    base = None
    for path in models:
        ck = torch.load(path, map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
        stride = cfg.get("stride", 1); st_.STRIDE = stride; st_.S = 4 if stride == 1 else max(2, 4 // stride); st_.LATENCY = 24 // stride
        m = st_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); m.begin()
        sil = ((st["floor"] - st["mean"]) / st["std"])[None]; m.silence.copy_(sil[0])
        items = st_.load_items_norm(data, ["v0"], stride, st)
        t0 = time.time(); res = []
        with torch.no_grad():
            for c in range(0, len(items), 200):
                res += run(m, items[c:c + 200], sil)
                print(f"  {path}: {len(res)}/{len(items) // 2}  exact so far {sum(r[0] for r in res) / len(res):.3f}  [{(time.time() - t0) / 60:.1f} min]", flush=True)
        n = len(res); ex = sum(r[0] for r in res) / n; sim = sum(r[1] for r in res) / n
        line = f"SCORE {path}: exact {ex:.4f}  match {sim:.4f}  (n={n}, {len({(items[2 * i][2], items[2 * i + 1][2], items[2 * i + 1][1]) for i in range(n)})} different conversations)"
        if base is None: base = [r[0] for r in res]
        else:
            d = [r[0] - b for r, b in zip(res, base)]; mu = sum(d) / n; groups = {}
            for i, x in enumerate(d): groups.setdefault((items[2 * i][2], items[2 * i + 1][2], items[2 * i + 1][1]), []).append(x - mu)      # repeats of a sentence are not independent
            se = math.sqrt(sum(sum(g) ** 2 for g in groups.values())) / n
            line += f"  | vs {models[0]}: {mu:+.4f} +- {se:.4f}"
        print(line, flush=True)
        old = set("anna ben emma jack leo lily max mia noah sam tom zoe".split()); fam = {True: [], False: []}      # the 12 names of the first school
        for i, r in enumerate(res):
            q = items[2 * i + 1][2]
            if q == "what is my name": fam[items[2 * i][2].split()[-1] in old].append(r[0])
            elif q.startswith("who has"): fam[items[2 * i + 1][1] in old].append(r[0])
        print("   names as answers: " + " | ".join(f"{'much-practised' if k else 'rarely practised'} {sum(v) / max(len(v), 1):.2f} (n={len(v)})" for k, v in fam.items()), flush=True)
        kinds = {}
        for i, r in enumerate(res):
            q = items[2 * i + 1][2]
            k = "my name" if q == "what is my name" else "what i like" if q == "what do i like" else "what i have" if q == "what do i have" else "colour of MY thing" if q.startswith("what color is my") else "colour of THE thing" if q.startswith("what color is the") else "who has it"
            kinds.setdefault(k, []).append(r[0])
        print("   by kind: " + " | ".join(f"{k} {sum(v) / len(v):.2f} (n={len(v)})" for k, v in sorted(kinds.items())), flush=True)


if __name__ == "__main__":
    main()
