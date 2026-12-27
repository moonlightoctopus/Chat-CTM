# python eval_set.py ckpt.pt test1.pt [test2.pt ...]: free-running exact match + letter match on any test files (CPU)
import json, sys, time, torch
import stream as S_

torch.set_num_threads(6)
S_.COT_MAP.update(json.load(open("cot_map_t4r.json")))
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; stride = cfg.get("stride", 1)
S_.STRIDE = stride
if stride > 1: S_.S = max(2, 4 // stride)
S_.LATENCY = 24 // stride
m = S_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); sil = ((st["floor"] - st["mean"]) / st["std"]); m.silence.copy_(sil)
for pth in sys.argv[2:]:
    its = S_.load_items_norm(pth, ["v0"], stride, st); t = time.time()
    with torch.no_grad(): ex, sim = S_.fitness_eval(m, its, sil[None], "cpu", reps=1)
    print(f"{pth} exact {ex:.3f}  letter match {sim:.3f}  (n={len(its)}, {time.time() - t:.0f}s)", flush=True)
