"""PRE-TEST for a HEARING AREA (2026-12-07): dump what the frozen brain gives the hearing head, so a recurrent one can be tried on the CPU.
python evalout/hear_feats.py ckpt.pt out.pt"""
import json, random, sys, time, torch
sys.path.insert(0, ".")
import stream as S_
torch.set_num_threads(6); S_.COT_MAP.update(json.load(open("cot_map_t4r.json")))
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; S_.STRIDE = 2
m = S_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); sil = (st["floor"] - st["mean"]) / st["std"]
out = {}
SETS = [("farcol", "data_und_farcol.pt", 150), ("farwho", "data_und_farwho.pt", 150), ("familiar", "data_und_col.pt", 150), ("und2", "data_und2.pt", 4500), ("words", "data_und_words.pt", 2500)]
g = torch.Generator().manual_seed(4)
for name, path, n in SETS:
    its = S_.load_items_norm(path, ["v0", "v1"], 2, st); its = random.Random(5).sample(its, min(n, len(its)))
    order = sorted(range(len(its)), key=lambda i: len(its[i][0])); res = []; t0 = time.time(); B = 32
    for s in range(0, len(its), B):
        idx = order[s:s + B]; T = max(len(its[i][0]) for i in idx) + 12
        mel = torch.stack([torch.cat([its[i][0], sil.expand(T - len(its[i][0]), -1) + 0.3 * torch.randn(T - len(its[i][0]), 40, generator=g)]) for i in idx])
        fb = torch.full(mel.shape[:2], S_.NONE)
        with torch.no_grad():
            hs = [mel.new_zeros(len(idx), m.C, m.G, m.G, m.G) for _ in range(m.L)]; H = []
            for c in range(0, T, m.chunk):
                o = m._chunk(mel[:, c:c + m.chunk], fb[:, c:c + m.chunk], *hs); H.append(o[1]); hs = list(o[2:])
            heard = torch.cat(H, 1)
        for k, i in enumerate(idx):
            n_ = len(its[i][0]) + 12
            res.append((heard[k, :n_].half().clone(), mel[k, :n_].half().clone(), its[i][2] if len(its[i]) > 2 else None, its[i][1]))
        if (s // B) % 20 == 0: print(f"{name}: {s + len(idx)}/{len(its)}  {time.time() - t0:.0f}s", flush=True)
    out[name] = res
torch.save({"sets": out, "head_w": m.hear_head.weight.detach(), "head_b": m.hear_head.bias.detach(), "sil": sil}, sys.argv[2])
print("FEATS DONE", flush=True)
