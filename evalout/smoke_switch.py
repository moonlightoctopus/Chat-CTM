"""CPU smoke test of --recall_switch (dose first, then a plain mix, in one run)."""
"""CPU smoke test of --rl_only: a short real stream.py run from nUp1 (tiny batch), then reload; checks what changed and what stayed."""
import json, os, subprocess, sys, tempfile
sys.path.insert(0, ".")
a = json.load(open("evalout/rl_base_args.json"))["args"]
def drop(k, n=1):
    if k in a: i = a.index(k); del a[i:i + 1 + n]
def setv(k, v): a[a.index(k) + 1] = v
for k in ("--fast_loss", "--fast_gru", "--amp"): drop(k, 0)
for k in ("--fast_impl", "--pmath", "--data2", "--data2_tags", "--math_test", "--recall_test"): drop(k)
out = os.path.join(tempfile.gettempdir(), "nSmokeSW.pt")
setv("--init", "pilot/nUp1.pt"); setv("--data", "data_und.pt"); setv("--voice", "v0"); setv("--test_data", "data_recall_test.pt"); setv("--out", out); setv("--final_eval", "0"); setv("--minutes", "3"); setv("--bs", "2")
if "evalout" not in a[a.index("--recipe") + 1] and not os.path.exists(a[a.index("--recipe") + 1]): setv("--recipe", "evalout/rq_ctc_lr2.py")
a += ["--recall_p", "0.5", "--recall_multi", "1.0", "--recall_switch", "0.4", "--recall_p_end", "0.15", "--recall_multi_end", "0.5"]
r = subprocess.run([sys.executable, "stream.py"] + a, capture_output=True, text=True, timeout=560, env=dict(os.environ, OMP_NUM_THREADS="6"))
lines = (r.stdout + r.stderr).split("\n")
print("exit", r.returncode); print("\n".join(l[:200] for l in lines if l.startswith(("MEMORY", "done")) or "Traceback" in l or "Error" in l))
if r.returncode: print("\n".join(lines[-25:])); sys.exit(1)
