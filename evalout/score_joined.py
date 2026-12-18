"""CEILING test for "replay" recall: the told sentence and the question are played as ONE utterance (no "okay" between), so the ordinary within-turn
listening memory can read the fact.  If a model that is poor across turns is good here, then putting the old SOUND back in front of that reader would solve recall.
python evalout/score_joined.py model.pt [model2.pt ...]   (same 900 cases as score_recall.py, this PC's CPU)"""
import sys, time, difflib
sys.path.insert(0, "."); sys.path.insert(0, "evalout")
import torch, stream as st_
import score_recall as sr

torch.set_num_threads(8)


def run(m, items, sil):                                                        # items: (mel, reply, prompt), one per conversation
    ss = [st_.make_stream(items, sil, 1, st_._Seq(items[i:i + 1], i), splice=False) for i in range(len(items))]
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
            got = "".join(c for t_, c in said[b] if pend <= t_ < rend); res.append((float(got == reply), got, reply, say))
    return res


def main():
    for path in sys.argv[1:]:
        ck = torch.load(path, map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
        stride = cfg.get("stride", 1); st_.STRIDE = stride; st_.S = 4 if stride == 1 else max(2, 4 // stride); st_.LATENCY = 24 // stride
        m = st_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); m.begin()
        sil = ((st["floor"] - st["mean"]) / st["std"])[None]; m.silence.copy_(sil[0])
        items = st_.load_items_norm("data_recall_testbig.pt", ["v0"], stride, st)
        joined = [(torch.cat([items[i][0], sil.expand(12, -1), items[i + 1][0]]), items[i + 1][1], items[i][2] + " " + items[i + 1][2]) for i in range(0, len(items), 2)]
        t0 = time.time(); res = []
        with torch.no_grad():
            for c in range(0, len(joined), 100):
                res += run(m, joined[c:c + 100], sil)
        kinds = {}
        for i, r in enumerate(res):
            q = items[2 * i + 1][2]
            k = "my name" if q == "what is my name" else "what i like" if q == "what do i like" else "what i have" if q == "what do i have" else "colour of MY thing" if q.startswith("what color is my") else "colour of THE thing" if q.startswith("what color is the") else "who has it"
            kinds.setdefault(k, []).append(r[0])
        print(f"JOINED {path}: exact {sum(r[0] for r in res) / len(res):.4f}  (n={len(res)}, {(time.time() - t0) / 60:.1f} min)", flush=True)
        print("   by kind: " + " | ".join(f"{k} {sum(v) / len(v):.2f} (n={len(v)})" for k, v in sorted(kinds.items())), flush=True)
        for r, i in [(res[i], i) for i in range(len(res)) if items[2 * i + 1][2] == "what is my name"][:4]: print(f"      e.g. '{r[3]}' -> '{r[1]}' (want '{r[2]}')", flush=True)


if __name__ == "__main__":
    main()
