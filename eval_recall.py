"""python eval_recall.py ckpt.pt [test.pt]: the trainer's final RECALL line (told earlier, asked later) on the CPU, for any model and test file."""
import json, sys, time, torch
import stream as S_
torch.set_num_threads(4)
S_.COT_MAP.update(json.load(open("cot_map_t4r.json")))
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; stride = cfg.get("stride", 1)
S_.STRIDE = stride
if stride > 1: S_.S = max(2, 4 // stride)
S_.LATENCY = 24 // stride
m = S_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); sil = ((st["floor"] - st["mean"]) / st["std"]); m.silence.copy_(sil)
path = sys.argv[2] if len(sys.argv) > 2 else "data_recall_mix2_test.pt"
its = S_.load_items_norm(path, ["v0"], stride, st); t = time.time()
with torch.no_grad(): ex, sim = S_.fitness_eval(m, its, sil[None], "cpu", reps=1, group=2, skip=("okay",))
print(f"RECALL {sys.argv[1]} on {path}: exact {ex:.4f} match {sim:.4f} (n={len(its)//2}, {time.time()-t:.0f}s)", flush=True)
