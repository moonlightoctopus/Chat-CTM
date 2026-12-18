"""CPU smoke test of --predict_w: a few real training steps from a finished model on tiny data, then load what it saved."""
import os, subprocess, sys, tempfile
sys.path.insert(0, "."); sys.path.insert(0, "evalout")
import torch, mk_w, mkchain_night as N

a = mk_w.make("x", "pilot/nHr5.pt", "out/nSmoke.pt", 4, "H")
for k, v in (("--data", "data_und.pt"), ("--voice", "v0"), ("--test_data", "data_und_col.pt"), ("--bs", "2"), ("--final_eval", "0"), ("--recipe", "evalout/rq_ctc_lr2.py")): N.setv(a, k, v)
for k in ("--data2", "--math_test"): N.drop(a, k)
out = os.path.join(tempfile.gettempdir(), "nSmokeP.pt")
N.setv(a, "--out", out)
a += ["--predict_w", "0.1", "--autosave_min", "0"]
if "--area" not in a: a += ["--area"]
r = subprocess.run([sys.executable, "stream.py"] + a, capture_output=True, text=True, timeout=1000, env=dict(os.environ, OMP_NUM_THREADS="3"))
lines = (r.stdout + r.stderr).split("\n")
print("exit", r.returncode); print("\n".join(l[:260] for l in lines if l.startswith(("it ", "init", "added")) or "Error" in l or "Traceback" in l))
if r.returncode == 0:
    import stream as S_
    ck = torch.load(out, map_location="cpu"); m = S_.build(ck["cfg"]); m.load_state_dict(ck["model"]); 
    print("saved model reloads; pipe_predict =", ck["cfg"].get("pipe_predict"), "| predictor weights:", tuple(m.hear_area.pred.weight.shape)); os.remove(out)
else: print("\n".join(lines[-25:]))
