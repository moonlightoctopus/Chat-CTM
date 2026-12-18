"""PRE-TEST for a listening memory (2026-12-07): dump what the FROZEN brain hears for every "say ..." sentence, so a small look-back decoder can be tried on the CPU.
python evalout/pre_feats.py ckpt.pt out.pt   ->  dict: items -> (heard fp16 [T,768], hear-head letter probs fp16 [T,257], mel fp16 [T,40], reply)"""
import json, sys, time, torch
sys.path.insert(0, ".")
import stream as S_

torch.set_num_threads(int(__import__("os").environ.get("NT", "6")))
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; stride = cfg.get("stride", 1)
S_.STRIDE = stride
m = S_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); sil = ((st["floor"] - st["mean"]) / st["std"])
out = {}
for name in ("words", "say"):
    its = S_.load_items_norm(f"data_und_{name}.pt", ["v0"], stride, st)
    order = sorted(range(len(its)), key=lambda i: len(its[i][0])); res = [None] * len(its); t0 = time.time(); B = 32
    g = torch.Generator().manual_seed(4)
    for s in range(0, len(its), B):
        idx = order[s:s + B]; T = max(len(its[i][0]) for i in idx) + 8
        mel = torch.stack([torch.cat([its[i][0], sil.expand(T - len(its[i][0]), -1) + 0.3 * torch.randn(T - len(its[i][0]), 40, generator=g)]) for i in idx])
        fb = torch.full(mel.shape[:2], S_.NONE)
        with torch.no_grad():
            hs = [mel.new_zeros(len(idx), m.C, m.G, m.G, m.G) for _ in range(m.L)]; H = []
            for c in range(0, T, m.chunk):
                o = m._chunk(mel[:, c:c + m.chunk], fb[:, c:c + m.chunk], *hs); H.append(o[1]); hs = list(o[2:])
            heard = torch.cat(H, 1); p = m.hear_head(heard).softmax(-1)
        for k, i in enumerate(idx):
            n = len(its[i][0]) + 8
            res[i] = (heard[k, :n].half().clone(), p[k, :n].half().clone(), mel[k, :n].half().clone(), its[i][1])
        if (s // B) % 40 == 0: print(f"{name}: {s + len(idx)}/{len(its)}  {time.time() - t0:.0f}s", flush=True)
    out[name] = res
    torch.save(out, sys.argv[2])
print("FEATS DONE", flush=True)
