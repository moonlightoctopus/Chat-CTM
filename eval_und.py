"""python eval_und.py ckpt.pt : score a model on the never-practised UNDERSTANDING sentences (data_und_*.pt, build_und.py), on the CPU.
Same scoring as the trainer's 'MATH data_und_*.pt' lines (stream.fitness_eval: free-running, 3 exchanges per stream, exact reply)."""
import json, sys, time, torch
import stream as S_

torch.set_num_threads(6)
S_.COT_MAP.update(json.load(open("cot_map_t4r.json")))
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; stride = cfg.get("stride", 1)
S_.STRIDE = stride
if stride > 1: S_.S = max(2, 4 // stride)
S_.LATENCY = 24 // stride
m = S_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); sil = ((st["floor"] - st["mean"]) / st["std"]); m.silence.copy_(sil)
for name in ("col", "who", "yn", "say", "new", "pick"):
    its = S_.load_items_norm(f"data_und_{name}.pt", ["v0"], stride, st); t = time.time()
    with torch.no_grad(): ex, sim = S_.fitness_eval(m, its, sil[None], "cpu", reps=1)
    print(f"und_{name:5s} exact {ex:.3f}  letter match {sim:.3f}  (n={len(its)}, {time.time() - t:.0f}s)", flush=True)
