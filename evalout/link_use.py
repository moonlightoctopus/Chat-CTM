import json, sys, torch
sys.path.insert(0, ".")
import stream as S_
torch.set_num_threads(6)
S_.COT_MAP.update(json.load(open("cot_map_t4r.json"))); S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
ck = torch.load("pilot/nU3.pt", map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; sil = ((st["floor"] - st["mean"]) / st["std"])
w = ck["model"]["inner.weight"]; print(f"link weights: rms {float(w.pow(2).mean().sqrt()):.4f}, max {float(w.abs().max()):.3f} | speech-area input weights (motor_in) rms {float(ck['model']['motor_in.weight'].pow(2).mean().sqrt()):.4f}")
words = S_.load_items_norm("data_und_words.pt", ["v0"], 2, st); import random; sub = random.Random(3).sample([x for x in words if len(x[2].split()) == 2], 80)
for name, scale in (("link on", 1.0), ("link cut", 0.0)):
    m = S_.build(cfg); sd = dict(ck["model"]); sd["inner.weight"] = w * scale; m.load_state_dict(sd); m.eval(); m.silence.copy_(sil)
    for tn, its in (("practised one-word", sub), ("unpractised say", S_.load_items_norm("data_und_say.pt", ["v0"], 2, st))):
        with torch.no_grad(): ex, sim = S_.fitness_eval(m, its, sil[None], "cpu", reps=1)
        print(f"  {name:8s} {tn:20s} exact {ex:.3f} match {sim:.3f}")
