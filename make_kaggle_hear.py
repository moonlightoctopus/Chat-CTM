"""python make_kaggle_hear.py <slug> <minutes> <arm> <arm> ...   -> kaggle_kernel_<slug>/ (code bundled in the script; one arm per GPU, run side by side)"""
import base64, io, json, os, sys, tarfile

slug, minutes, arms = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
here = os.path.dirname(os.path.abspath(__file__))
FILES = ["stream.py", "pipes.py", "pipes_fast.py", "ca.py", "hear_area.py", "gru_graph.py", "listen_mem.py", "kaggle_hear.py", "far_words.json"]
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    for f in FILES: t.add(os.path.join(here, f), arcname=f)

TEMPLATE = r'''import base64, glob, io, os, subprocess, tarfile, time
os.makedirs("/tmp/ctm", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("__BLOB__"))).extractall("/tmp/ctm", filter="data")
os.chdir("/tmp/ctm")
found = glob.glob("/kaggle/input/**/init_nTr5.pt", recursive=True)
assert found, "dataset not mounted: " + str(glob.glob("/kaggle/input/*"))
data = os.path.dirname(found[0])
gpus = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.strip().split("\n")
print(data, gpus, flush=True)
ARMS = __ARMS__
procs = {}
for i, arm in enumerate(ARMS):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % len(gpus)), OMP_NUM_THREADS="2")
    procs[arm] = subprocess.Popen(["python", "-u", "kaggle_hear.py", arm, data, "/kaggle/working", "__MINUTES__"], stdout=open(f"/kaggle/working/{arm}.log", "w"), stderr=subprocess.STDOUT, env=env)
    time.sleep(60)                                                               # not both loading 3 GB at the same moment
shown = {a: 0 for a in ARMS}
while True:
    done = all(p.poll() is not None for p in procs.values())
    for arm in ARMS:
        lines = open(f"/kaggle/working/{arm}.log").read().split("\n")[:-1]
        for l in lines[shown[arm]:]:
            if "step " not in l or "TEST" in l or done: print(l[:400], flush=True)
        shown[arm] = len(lines)
    if done: break
    time.sleep(60)
print("exit codes", {a: p.returncode for a, p in procs.items()}, flush=True)
assert all(p.returncode == 0 for p in procs.values()), "an arm failed"
'''
script = TEMPLATE.replace("__BLOB__", base64.b64encode(buf.getvalue()).decode()).replace("__ARMS__", json.dumps(arms)).replace("__MINUTES__", str(minutes))
out = os.path.join(here, "kaggle_kernel_" + slug); os.makedirs(out, exist_ok=True)
open(os.path.join(out, "script.py"), "w", encoding="utf8").write(script)
json.dump(dict(id=f"YOUR_KAGGLE_USER/{slug}", title=slug.replace("-", " ").title(), code_file="script.py", language="python", kernel_type="script", is_private=True, enable_gpu=True,
               enable_internet=False, dataset_sources=["YOUR_KAGGLE_USER/chatctm-hear"], competition_sources=[], kernel_sources=[]), open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
print("wrote", out, f"({len(script) // 1024} KB, arms {arms}, {minutes} min)")
