"""Dry run of a queued job on the CPU (no GPU flags, tiny batch, under a minute of training): proves every file the job needs is in place.
The run folder must also hold the data_*.pt files and out/<starting model>.pt, which make_context.py does not copy.
python docker/check_cpu.py docker/app/run docker/app/queue/z13a_general.json"""
import json, os, subprocess, sys, tempfile
run, job = sys.argv[1], sys.argv[2]
a = json.load(open(job))["args"]
for k in ("--fast_loss", "--fast_gru", "--amp", "--fast_core"):
    if k in a: a.remove(k)
for k in ("--fast_impl", "--pmath", "--math_test"):
    if k in a: i = a.index(k); del a[i:i + 2]
def setv(k, v): a[a.index(k) + 1] = v
out = os.path.join(tempfile.gettempdir(), "nDockerCheck.pt")
setv("--minutes", "0.5"); setv("--bs", "2"); setv("--final_eval", "0"); setv("--out", out)
r = subprocess.run([sys.executable, "stream.py"] + a, cwd=run, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="6"))
lines = (r.stdout + r.stderr).split("\n")
print("exit", r.returncode); print("\n".join(l[:200] for l in lines if l.startswith(("MEMORY practice:", "extra practice", "done")) or "Error" in l or "Traceback" in l))
if r.returncode: print("\n".join(lines[-20:]))
sys.exit(r.returncode)
