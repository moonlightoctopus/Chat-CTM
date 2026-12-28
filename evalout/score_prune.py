"""PRUNE/QUANTISE TEST (2026-12-28): arg model.pt@qB (round every >=2-D weight to B bits, symmetric per tensor) or @pP (zero the P percent smallest-magnitude weights of every >=2-D tensor) -> how many multiplies/bits the trained model can lose.
ANALOG-MISMATCH TEST (2026-12-27): like score_chat.py but arg is model.pt@SIGMA: every weight of the pipe core (state-dict keys starting "layers.") is multiplied by (1+SIGMA*N(0,1)), fixed per run, like part mismatch on a chip.  Same call = comparable.
Ordinary questions (data_p16u.pt, unseen phrasings), free-running, on this PC's CPU.  python evalout/score_chat.py model.pt[:norecall] ..."""
import sys, time
sys.path.insert(0, ".")
import torch, stream as st_
import json
st_.COT_MAP.clear(); st_.COT_MAP.update(json.load(open("cot_map_t4yv.json")))      # sums are answered by counting aloud; without this their reply is judged as the bare number
torch.set_num_threads(int(__import__("os").environ.get("CTM_THREADS", "4")))
import math
base_each = None
for arg in sys.argv[1:]:
    mode = arg.split("@")[1] if "@" in arg else ""; sig = 0.0; arg = arg.split("@")[0]
    path, off = (arg[:-9], True) if arg.endswith(":norecall") else (arg, False)
    ck = torch.load(path, map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
    stride = cfg.get("stride", 1); st_.STRIDE = stride; st_.S = 4 if stride == 1 else max(2, 4 // stride); st_.LATENCY = 24 // stride
    m = st_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); m.begin()
    if mode == "axis":                                                               # zero the 20 off-axis taps of every depthwise pipe kernel (6 face neighbours + centre stay)
        msk = torch.zeros(1, 1, 3, 3, 3); msk[0, 0, 1, 1, 1] = 1
        for d in (-1, 1): msk[0, 0, 1 + d, 1, 1] = msk[0, 0, 1, 1 + d, 1] = msk[0, 0, 1, 1, 1 + d] = 1
        with torch.no_grad():
            for n_, p_ in m.named_parameters():
                if n_.startswith("layers.") and n_.endswith("pipes.0.weight"): p_.mul_(msk)
        mode = ""
    if mode:
        with torch.no_grad():
            for n_, p_ in m.named_parameters():
                if p_.dim() < 2 or n_.endswith(".cell"): continue
                if mode[0] == "s":                                                       # low-rank: keep this PERCENT of the smaller dimension (hardware: two thin matmuls instead of one big one)
                    if p_.dim() != 2 or min(p_.shape) < 128: continue
                    r_ = max(1, int(min(p_.shape) * int(mode[1:]) / 100)); U_, S_, V_ = torch.linalg.svd(p_.float(), full_matrices=False); p_.copy_((U_[:, :r_] * S_[:r_]) @ V_[:r_])
                elif mode[0] == "r":                                                       # per-output-row scale (each row of the tile gets its own gain)
                    L = 2 ** (int(mode[1:]) - 1) - 1; sc = (p_.abs().flatten(1).amax(1) / L).clamp(min=1e-12).view(-1, *([1] * (p_.dim() - 1))); p_.copy_((p_ / sc).round().clamp(-L, L) * sc)
                elif mode[0] == "q":
                    L = 2 ** (int(mode[1:]) - 1) - 1; sc = p_.abs().max() / L; p_.copy_((p_ / sc).round().clamp(-L, L) * sc)
                elif mode[0] == "p":
                    k = int(p_.numel() * int(mode[1:]) / 100)
                    if k > 0: th = p_.abs().flatten().kthvalue(k).values; p_.mul_((p_.abs() > th).float())
    if off:
        with torch.no_grad():
            for n in ("rc_out", "rw_out"):
                if hasattr(m.listen, n): getattr(m.listen, n).weight.zero_(); getattr(m.listen, n).bias.zero_()
    sil = ((st["floor"] - st["mean"]) / st["std"])[None]; m.silence.copy_(sil[0])
    items = st_.load_items_norm(__import__("os").environ.get("CHAT_DATA", "data_p16v.pt"), ["v0"], stride, st)
    t0 = time.time()
    with torch.no_grad(): ex, sim = st_.fitness_eval(m, items, sil, "cpu", reps=int(__import__("os").environ.get("CHAT_REPS", "3")))
    each = list(st_.EACH); extra = ""
    if base_each is None: base_each = each
    elif len(each) == len(base_each):
        d = [e[1] - b[1] for e, b in zip(each, base_each)]; mu = sum(d) / len(d); grp = {}
        for (g, _), x in zip(each, d): grp.setdefault(g, []).append(x - mu)
        extra = f"  | vs {sys.argv[1]}: {mu:+.4f} +- {math.sqrt(sum(sum(v) ** 2 for v in grp.values())) / len(d):.4f}"
    print(f"CHAT {path}@{mode or "none"}{' with recall OFF' if off else ''}: exact {ex:.4f} match {sim:.4f}  ({len(items)} phrasings x {__import__("os").environ.get("CHAT_REPS", "3")}, {(time.time() - t0) / 60:.1f} min){extra}", flush=True)
