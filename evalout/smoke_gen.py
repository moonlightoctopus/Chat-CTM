"""CPU smoke test of the general practice data (data_und_gen.pt, data_recall_gen.pt) from nUv1."""
"""CPU smoke test of --rl_only: a short real stream.py run from nUp1 (tiny batch), then reload; checks what changed and what stayed."""
import json, os, subprocess, sys, tempfile
sys.path.insert(0, ".")
a = json.load(open("evalout/rl_base_args.json"))["args"]
def drop(k, n=1):
    if k in a: i = a.index(k); del a[i:i + 1 + n]
def setv(k, v): a[a.index(k) + 1] = v
for k in ("--fast_loss", "--fast_gru", "--amp"): drop(k, 0)
for k in ("--fast_impl", "--pmath", "--data2", "--data2_tags", "--math_test", "--recall_test"): drop(k)
out = os.path.join(tempfile.gettempdir(), "nSmokeGen.pt")
setv("--init", "pilot/nUv1.pt"); setv("--data", "data_und.pt"); setv("--voice", "v0"); setv("--test_data", "data_recall_test.pt"); setv("--out", out); setv("--final_eval", "0"); setv("--minutes", "3"); setv("--bs", "2")
if "evalout" not in a[a.index("--recipe") + 1] and not os.path.exists(a[a.index("--recipe") + 1]): setv("--recipe", "evalout/rq_ctc_lr2.py")
setv("--recall", "data_recall_gen.pt"); a += ["--data2", "data_und_gen.pt,data_und_gen.pt", "--recall_p", "0.3", "--recall_multi", "0.5"]
r = subprocess.run([sys.executable, "stream.py"] + a, capture_output=True, text=True, timeout=560, env=dict(os.environ, OMP_NUM_THREADS="6"))
lines = (r.stdout + r.stderr).split("\n")
print("exit", r.returncode); print("\n".join(l[:220] for l in lines if l.startswith(("MEMORY", "done", "it ", "extra", "FITNESS")) or "Traceback" in l or "Error" in l))
if r.returncode: print("\n".join(lines[-25:])); sys.exit(1)
