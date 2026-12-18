"""Ordinary questions (data_p16u.pt, unseen phrasings), free-running, on this PC's CPU.  python evalout/score_chat.py model.pt[:norecall] ..."""
import sys, time
sys.path.insert(0, ".")
import torch, stream as st_
import json
st_.COT_MAP.clear(); st_.COT_MAP.update(json.load(open("cot_map_t4y.json")))      # sums are answered by counting aloud; without this their reply is judged as the bare number
torch.set_num_threads(int(__import__("os").environ.get("CTM_THREADS", "4")))
for arg in sys.argv[1:]:
    path, off = (arg[:-9], True) if arg.endswith(":norecall") else (arg, False)
    ck = torch.load(path, map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
    stride = cfg.get("stride", 1); st_.STRIDE = stride; st_.S = 4 if stride == 1 else max(2, 4 // stride); st_.LATENCY = 24 // stride
    m = st_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); m.begin()
    if off:
        with torch.no_grad():
            for n in ("rc_out", "rw_out"):
                if hasattr(m.listen, n): getattr(m.listen, n).weight.zero_(); getattr(m.listen, n).bias.zero_()
    sil = ((st["floor"] - st["mean"]) / st["std"])[None]; m.silence.copy_(sil[0])
    items = st_.load_items_norm("data_p16u.pt", ["v0"], stride, st)
    t0 = time.time()
    with torch.no_grad(): ex, sim = st_.fitness_eval(m, items, sil, "cpu", reps=int(__import__("os").environ.get("CHAT_REPS", "8")))
    print(f"CHAT {path}{' with recall OFF' if off else ''}: exact {ex:.4f} match {sim:.4f}  ({len(items)} phrasings x {__import__("os").environ.get("CHAT_REPS", "8")}, {(time.time() - t0) / 60:.1f} min)", flush=True)
