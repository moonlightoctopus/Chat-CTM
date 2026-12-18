import sys, torch
sys.path.insert(0, ".")
import stream as S_
torch.set_num_threads(3); torch.manual_seed(0)
S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
ck = torch.load("pilot/nM1.pt", map_location="cpu"); st = ck["stats"]; sil = (st["floor"] - st["mean"]) / st["std"]
m = S_.build(ck["cfg"]); m.load_state_dict(ck["model"]); m.silence.copy_(sil); m.train()
its = S_.load_items_norm("data_und.pt", ["v0"], 2, st)
import random
sub = random.Random(4).sample(its, 8)
for mel, reply, say in sub:
    r = S_._look_rows([[(0, 10, 99, reply, say)]], 400)
    spots = "".join(say[min(len(say) - 1, int(float(f) * len(say)))] for f in r[2])
    print(f"  heard {say!r}\n     reply {reply!r} -> letters it is told to look at: {spots!r}")
mel, fb, tg, wins = S_.make_stream(sub[:3], sil[None], 3, S_._Seq(sub[:3], 1), splice=False)
rows = S_._look_rows([wins], len(tg)); m.listen.guide = rows
m(mel[None], fb[None]); L = m.listen.guide_loss; L.backward()
print("look rows", len(rows[0]), "| loss", float(L), "| grad wq %.4f wk %.4f val_in %.4f" % tuple(float(getattr(m.listen, n).weight.grad.norm()) for n in ("wq", "wk", "val_in")))
