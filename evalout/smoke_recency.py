"""CPU smoke test of --recall / --recall_mem: the memory aid's loss and gradients, then a short real stream.py run with the final recall score, then reload."""
import json, os, random, subprocess, sys, tempfile
sys.path.insert(0, "."); sys.path.insert(0, "evalout")
import torch, mk_w, mkchain_night as N
import stream as S_
torch.set_num_threads(6)
ck = torch.load("pilot/nTr5.pt", map_location="cpu"); st = ck["stats"]; S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
sil = (st["floor"] - st["mean"]) / st["std"]
rc = S_.load_items_norm("data_recall_test.pt", ["v0"], 2, st); others = S_.load_items_norm("data_und_col.pt", ["v0"], 2, st)[:20]
S_.RECALL = dict(pairs=[(rc[i], rc[i + 1]) for i in range(0, len(rc), 2)], p=1.0); S_.RECALL["asked"] = {q[2] for _, q in S_.RECALL["pairs"]}
random.seed(3)
M, FB, TG, wins = S_.batch(others, sil[None], 4, 3)
rows = S_._recall_rows(wins, TG.shape[1])
print("streams hold:", [w[4] for w in wins[0]])
print("memory-aid rows:", len(rows[0]), "| first: stream", int(rows[0][0]), "moment", int(rows[1][0]), "-> look back at moment %.0f" % rows[2][0])
m = S_.build(dict(ck["cfg"], pipe_recall=1)); miss = m.load_state_dict(ck["model"], strict=False); m.silence.copy_(sil); m.train()
print("new weights:", sorted({k.split(".")[1] for k in miss.missing_keys}))
m.listen.rguide = rows; m(M, FB); L = m.listen.rguide_loss; L.backward()
print("memory-aid loss %.3f | gradient on the new query %.2e" % (L.item(), m.listen.rc_q.weight.grad.abs().mean()))
del m
small = os.path.join(tempfile.gettempdir(), "rc_small.pt"); d = torch.load("data_recall_test.pt"); torch.save(dict(mels=d["mels"][:12], meta=d["meta"][:12], stats=d["stats"]), small)
tiny = os.path.join(tempfile.gettempdir(), "und_small.pt"); d = torch.load("data_und_col.pt"); torch.save(dict(mels=d["mels"][:9], meta=d["meta"][:9], stats=d["stats"]), tiny)
a = mk_w.make("x", "pilot/nRx1.pt", "out/nSmoke.pt", 2, "H")
for k, v in (("--data", "data_und.pt"), ("--voice", "v0"), ("--test_data", tiny), ("--bs", "2"), ("--final_eval", "1"), ("--recipe", "evalout/rq_ctc_lr2.py")): N.setv(a, k, v)
for k in ("--data2", "--math_test"): N.drop(a, k)
out = os.path.join(tempfile.gettempdir(), "nSmokeR.pt"); N.setv(a, "--out", out)
a += ["--recall", "data_recall.pt", "--recall_p", "0.9", "--recall_mem", "--recall_gate", "--recall_wide", "--recall_episode", "--recall_multi", "0.5", "--recall_update", "0.9", "--recall_recency", "--recall_test", small, "--autosave_min", "0"]
if "--area" not in a: a += ["--area"]
r = subprocess.run([sys.executable, "stream.py"] + a, capture_output=True, text=True, timeout=900, env=dict(os.environ, OMP_NUM_THREADS="6"))
lines = (r.stdout + r.stderr).split("\n")
print("exit", r.returncode); print("\n".join(l[:200] for l in lines if l.startswith(("MEMORY", "RECALL", "sentence cue", "sense of", "LEARNED", "added parts")) or "Traceback" in l))
if r.returncode == 0:
    c2 = torch.load(out, map_location="cpu"); m = S_.build(c2["cfg"]); m.load_state_dict(c2["model"]); print("saved model reloads; pipe_recall =", c2["cfg"].get("pipe_recall"), "| pipe_episode =", c2["cfg"].get("pipe_episode"), "| pipe_recency =", c2["cfg"].get("pipe_recency"), "| newness tensors", sum(k.startswith("listen.rc_age") for k in c2["model"])); os.remove(out)
else: print("\n".join(lines[-25:]))
