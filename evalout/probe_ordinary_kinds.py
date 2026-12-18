"""Where does a model fail on the big clean ordinary test (data_p16v.pt)?  Groups the answers by the kind of question (simple word rules) and lists some wrong ones.
python evalout/probe_ordinary_kinds.py model.pt [reps]"""
import sys, json, collections, re
sys.path.insert(0, ".")
import torch, stream as st_
torch.set_num_threads(4)
st_.COT_MAP.clear(); st_.COT_MAP.update(json.load(open("cot_map_t4yv.json")))
path = sys.argv[1]; reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
ck = torch.load(path, map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
stride = cfg.get("stride", 1); st_.STRIDE = stride; st_.S = 4 if stride == 1 else max(2, 4 // stride); st_.LATENCY = 24 // stride
m = st_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); m.begin()
sil = ((st["floor"] - st["mean"]) / st["std"])[None]; m.silence.copy_(sil[0])
items = st_.load_items_norm("data_p16v.pt", ["v0"], stride, st)
with torch.no_grad(): ex, sim = st_.fitness_eval(m, items, sil, "cpu", reps=reps)
print(f"{path}: exact {ex:.4f} on {len(st_.EACHD)} answers")
def kind(q):
    q = q.lower()
    if re.search(r"\b(plus|minus|take away|add|subtract|times)\b", q): return "sum/difference"
    if re.search(r"\b(bigger|larger|smaller|less|more|greater)\b", q): return "which is bigger/smaller"
    if re.search(r"after|before|follows|comes next|next number", q): return "number after/before"
    if re.search(r"how many letters|letters", q): return "letters in a word"
    if re.search(r"\bi am\b|my name", q): return "my name"
    if re.search(r"sound|say|noise", q): return "animal sound"
    if re.search(r"color|colour", q): return "colour"
    if re.search(r"hello|hi\b|hey|good (morning|night|evening)|bye|thanks|thank you|sorry|please|excuse|pardon", q): return "greeting/polite"
    if re.search(r"who are you|what are you|your name|how are you|feel|day", q): return "about the model"
    return "other"
by = collections.defaultdict(list); wrong = collections.defaultdict(list)
for q, r, g in st_.EACHD:
    k = kind(q); ok = float(g == r); by[k].append(ok)
    if not ok and len(wrong[k]) < 3: wrong[k].append((q, r, g))
for k, v in sorted(by.items(), key=lambda kv: sum(kv[1]) / len(kv[1])):
    print(f"{k:26} {sum(v) / len(v):.3f}  (n={len(v)})")
    for q, r, g in wrong[k]: print(f"      {q!r}: wanted {r!r}, said {g!r}")
