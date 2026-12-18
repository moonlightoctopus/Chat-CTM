"""CPU smoke test: a few training steps of the W job with --area on tiny data, with a stand-in hear_pre.pt (removed afterwards)."""
import os, subprocess, sys, tempfile
sys.path.insert(0, "."); sys.path.insert(0, "evalout")
import torch, mk_w, mkchain_night as N, hear_area

a = mk_w.make("x", "pilot/nM3.pt", "out/nSmoke.pt", 1, "W")
for k, v in (("--data", "data_und.pt"), ("--voice", "v0"), ("--test_data", "data_und_col.pt"), ("--bs", "2"), ("--final_eval", "0"), ("--recipe", "evalout/rq_ctc_lr2.py")): N.setv(a, k, v)
for k in ("--data2", "--math_test"): N.drop(a, k)
N.setv(a, "--out", os.path.join(tempfile.gettempdir(), "nSmoke.pt"))
a += ["--area", "--autosave_min", "0"]
made = not os.path.exists("hear_pre.pt")
if made:
    sd = hear_area.HearArea(768).state_dict(); sd["lin.weight"] = torch.randn(257, 768) * 0.01; sd["lin.bias"] = torch.zeros(257); torch.save(sd, "hear_pre.pt")
try:
    r = subprocess.run([sys.executable, "stream.py"] + a, capture_output=True, text=True, timeout=1200, env=dict(os.environ, OMP_NUM_THREADS="2"))
    print("exit", r.returncode); print("\n".join((r.stdout + r.stderr).split("\n")[-30:])[:4000])
finally:
    if made: os.remove("hear_pre.pt")
