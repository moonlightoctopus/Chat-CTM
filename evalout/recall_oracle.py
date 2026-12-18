"""WHERE or WHAT?  When the recall memory fails, is it looking in the wrong place, or is what it brings back too vague?
The answer is teacher-forced; at the moments of the recalled word's letters the attention is replaced by a look exactly at where that letter was heard.
python evalout/recall_oracle.py model.pt [conversations]   (this PC's CPU)"""
import sys, random, math
sys.path.insert(0, ".")
import torch, torch.nn.functional as F, stream as S_

torch.set_num_threads(8)


def main():
    ck = torch.load(sys.argv[1], map_location="cpu"); n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    cfg = ck["cfg"]; st = ck["stats"]; stride = cfg.get("stride", 1); S_.STRIDE = stride; S_.S = 2; S_.LATENCY = 12
    sil = (st["floor"] - st["mean"]) / st["std"]
    m = S_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); m.begin(); m.silence.copy_(sil)
    L = m.listen
    items = S_.load_items_norm("data_recall_testbig.pt", ["v0"], stride, st); pairs = [(items[i], items[i + 1]) for i in range(0, len(items), 2)]
    pairs = random.Random(5).sample(pairs, n)
    S_.RECALL = dict(pairs=pairs, p=1.0); S_.RECALL["asked"] = {q[2] for _, q in pairs}
    mode = {"m": "own", "rows": None, "width": 1.5}

    def recall(v, clock, sound, spoke, cur, h1, causal):                       # listen_mem._recall with the look replaceable
        ps = L._pos(clock).to(v.dtype)
        k = L.rc_k(v) + L.rc_pk(ps); val = L.rc_v(v) + L.rc_pv(ps)
        old = causal[None] & sound[:, None, :] & (spoke[:, None, :] < cur[:, :, None])
        mask = torch.cat([~old.any(-1, keepdim=True), old], -1)
        z = k.new_zeros(v.shape[0], 1, L.dh); k = torch.cat([z, k], 1); val = torch.cat([z, val], 1)
        q = L.rc_q(h1.to(v.dtype))
        att = ((q @ k.transpose(1, 2)) / math.sqrt(L.dh)).masked_fill(~mask, float("-inf")).softmax(-1)
        if mode["m"] == "right place":
            ib, it, spot = mode["rows"]; pos = torch.arange(att.shape[-1]).float() - 1.0
            for b, t, s in zip(ib.tolist(), it.tolist(), spot.tolist()):
                for u in range(max(0, t - 2), min(att.shape[1], t + S_.S)):
                    w = (-0.5 * ((pos - s) / mode["width"]) ** 2).masked_fill(~mask[b, u], float("-inf")); w[0] = float("-inf")
                    if torch.isfinite(w).any(): att[b, u] = w.softmax(-1)
        got = att @ val
        L.rguide_loss = None
        out = L.rc_out(got) * (0.0 if mode["m"] == "no memory" else 1.0)
        return out * torch.sigmoid(L.rc_gate(h1)) if L.recall == 2 else out
    L._recall = recall

    batches = []
    for c in range(0, n, 20):
        ss = [S_.make_stream([p[0]], sil[None], 2, S_._Seq([p[0], p[1]], c + j), splice=False) for j, p in enumerate(pairs[c:c + 20])]
        T = max(len(x[0]) for x in ss)
        M = torch.stack([torch.cat([x[0], sil.expand(T - len(x[0]), -1)]) for x in ss])
        FB = torch.stack([F.pad(x[1], (0, T - len(x[1])), value=S_.NONE) for x in ss]); TG = torch.stack([F.pad(x[2], (0, T - len(x[2])), value=S_.QUIET) for x in ss])
        batches.append((M, FB, TG, [x[3] for x in ss]))
    for name, width in (("own", 0), ("right place", 1.5), ("right place", 4.0), ("no memory", 0)):
        mode["m"], mode["width"] = name, width
        res = {}                                                             # kind -> [letters right, letters, words right, words]
        for M, FB, TG, wins in batches:
            rows = S_._recall_rows(wins, TG.shape[1]); mode["rows"] = rows
            with torch.no_grad():
                torch.manual_seed(1); out = m(M, FB); out = out[0] if isinstance(out, tuple) else out
            said = out.argmax(-1)
            per = {}
            for b, t in zip(rows[0].tolist(), rows[1].tolist()): per.setdefault(b, []).append(int(said[b, t] == TG[b, t]))
            for b, hits in per.items():
                q = wins[b][-1][4]
                kind = "name" if q == "what is my name" or q.startswith("who has") else "colour" if q.startswith("what color") else "animal" if q == "what do i have" else "food"
                r = res.setdefault(kind, [0, 0, 0, 0]); r[0] += sum(hits); r[1] += len(hits); r[2] += int(all(hits)); r[3] += 1
        print(f"  {name}{f' (width {width})' if width else ''}: " + " | ".join(f"{k} letters {v[0] / v[1]:.2f} word {v[2] / v[3]:.2f} (n={v[3]})" for k, v in sorted(res.items())), flush=True)


if __name__ == "__main__":
    main()
