"""python evalout/ablate_grid.py ckpt.pt [n] : how much does the trained model rely on its 3D grid?  Never-practised colour and who-has questions, three ways:
  whole      the model as it is
  no-grid    the pipe layers add nothing (only the ear's own layer reaches the mouth and the hearing head)
  grid-gone  nothing at all comes out of the grid (the hearing area and the listening memory still get the raw sound)"""
import json, sys, torch
sys.path.insert(0, ".")
import stream as S_
torch.set_num_threads(6); S_.COT_MAP.update(json.load(open("cot_map_t4y.json")))
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
N = int(sys.argv[2]) if len(sys.argv) > 2 else 80
sil = (st["floor"] - st["mean"]) / st["std"]


def make(mode):
    m = S_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); m.silence.copy_(sil)
    if mode != "whole":
        for lay in m.layers:
            old = lay.gates
            lay.gates = lambda x, old=old: (lambda a, b: (a, torch.zeros_like(b)))(*old(x))
    if mode == "grid-gone":
        old_in = m._input
        m._input = lambda mel, fb: torch.zeros_like(old_in(mel, fb))
    return m


def run(m, items):
    torch.manual_seed(3)
    ss = [S_.make_stream([it], sil[None], 1, S_._Seq([it], 11 + i), splice=False) for i, it in enumerate(items)]
    B = len(ss); T = max(len(x[0]) for x in ss)
    M = torch.stack([torch.cat([x[0], sil[None].expand(T - len(x[0]), -1)]) for x in ss])
    said = [[] for _ in range(B)]; fbc = [S_.NONE] * B; left = [0] * B; prev = [S_.QUIET] * B; x, h = m.zero_state(B, M)
    with torch.no_grad():
        for t in range(T):
            fbv = torch.tensor([fbc[b] if left[b] > 0 else S_.NONE for b in range(B)]); left = [v - 1 for v in left]
            x, h = m.step(x, h, M[:, t], fbv)
            for b, c in enumerate(m.speak_logits(x).argmax(1).tolist()):
                if c != S_.QUIET and c != prev[b]: said[b].append((t, chr(c))); fbc[b], left[b] = c, S_.S
                prev[b] = c
    return [(ss[b][3][0][3], "".join(c for t_, c in said[b] if ss[b][3][0][1] <= t_ < ss[b][3][0][2])) for b in range(B)]


sets = {n: S_.load_items_norm(f"data_und_{n}.pt", ["v0"], 2, st)[:N] for n in ("col", "who")}
for mode in ("whole", "no-grid", "grid-gone"):
    m = make(mode)
    for n, its in sets.items():
        rows = run(m, its)
        print(f"{mode:10s} und_{n}: exact {sum(w == g for w, g in rows) / len(rows):.3f} (n={len(rows)})   e.g. want '{rows[0][0]}' said '{rows[0][1]}'", flush=True)
