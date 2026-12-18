"""Which ordinary answers are wrong on this PC?  python evalout/diag_chat.py model.pt group"""
import sys, difflib
sys.path.insert(0, ".")
import torch, stream as st_
torch.set_num_threads(6)
path, group = sys.argv[1], int(sys.argv[2])
ck = torch.load(path, map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
stride = cfg.get("stride", 1); st_.STRIDE = stride; st_.S = 4 if stride == 1 else max(2, 4 // stride); st_.LATENCY = 24 // stride
m = st_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); m.begin()
sil = ((st["floor"] - st["mean"]) / st["std"])[None]; m.silence.copy_(sil[0])
items = st_.load_items_norm("data_p16u.pt", ["v0"], stride, st)
rec = []
orig = st_.difflib.SequenceMatcher
def spy(a, got, reply): rec.append((got, reply)); return orig(a, got, reply)
st_.difflib.SequenceMatcher = spy
with torch.no_grad(): ex, sim = st_.fitness_eval(m, items, sil, "cpu", reps=1, group=group)
by = {}
for i, (g, r) in enumerate(rec): by.setdefault(i % group, []).append(g == r)
print(f"group {group}: exact {ex:.3f} | by turn", {k + 1: round(sum(v) / len(v), 3) for k, v in by.items()})
print("wrong:", [(g, r) for g, r in rec if g != r][:14])
