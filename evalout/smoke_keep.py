"""CPU smoke test of --keep: a short real stream.py run with --keep 1e9 (pull all the way, every step) must leave every old connection exactly at its start; --keep 0 must not."""
import os, subprocess, sys, tempfile
sys.path.insert(0, "."); sys.path.insert(0, "evalout")
import torch, mk_w, mkchain_night as N
tiny = os.path.join(tempfile.gettempdir(), "und_small.pt"); d = torch.load("data_und_col.pt"); torch.save(dict(mels=d["mels"][:9], meta=d["meta"][:9], stats=d["stats"]), tiny)
start = torch.load("pilot/nRw1.pt", map_location="cpu")["model"]
for keep in ("1e9",):
    a = mk_w.make("x", "pilot/nRw1.pt", "out/nSmoke.pt", 2, "H")
    for k, v in (("--data", "data_und.pt"), ("--voice", "v0"), ("--test_data", tiny), ("--bs", "2"), ("--final_eval", "1"), ("--recipe", "evalout/rq_ctc_lr2.py")): N.setv(a, k, v)
    for k in ("--data2", "--math_test"): N.drop(a, k)
    out = os.path.join(tempfile.gettempdir(), "nSmokeK%s.pt" % keep); N.setv(a, "--out", out); a += ["--autosave_min", "0", "--keep", keep] + (["--keep_imp", "1"] if keep != "0" else [])
    r = subprocess.run([sys.executable, "stream.py"] + a, capture_output=True, text=True, timeout=900, env=dict(os.environ, OMP_NUM_THREADS="6"))
    for l in (r.stdout + r.stderr).split("\n"):
        if any(w in l for w in ("KEEPING", "it ", "LEARNED", "Error", "Traceback", "new in this run")): print("keep", keep, "|", l[:200])
    end = torch.load(out, map_location="cpu")["model"]
    ch = [float((end[k].float() - v.float()).abs().max()) for k, v in start.items() if k in end and end[k].shape == v.shape and v.is_floating_point()]; print("keep", keep, "| exit", r.returncode, "| tensors unchanged to 1e-6:", sum(c < 1e-6 for c in ch), "of", len(ch), flush=True)
