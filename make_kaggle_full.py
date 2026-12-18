"""python make_kaggle_full.py <slug> <arms.json>  ->  kaggle_kernel_<slug>/ : runs the FULL model's laptop-style jobs (stream.py train ...) on Kaggle's two T4s, one arm per GPU, side by side.
arms.json = {"name": [stream.py args...], ...}.  Needs datasets YOUR_KAGGLE_USER/chatctm-hear (big data) and YOUR_KAGGLE_USER/chatctm-full (small tests, recall, start models in kaggle_ds_full/)."""
import base64, glob, io, json, os, sys, tarfile

slug, arms_file = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__)); arms = json.load(open(arms_file))
for _n, _a in arms.items():                                          # --amp16 on T4 makes EVERY gradient NaN and the steps are silently skipped (found 2026-12-12): full precision only
    if "--amp16" in _a and "--grad_check" not in _a: _a.remove("--amp16"); print("removed --amp16 from arm", _n)
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    for f in glob.glob(os.path.join(here, "*.py")): t.add(f, arcname=os.path.basename(f))
    for f in ["cot_map_t4y.json", "cot_map_t4r_ops.json", "far_words.json"]: t.add(os.path.join(here, f), arcname=f)
    t.add(os.path.join(here, "evalout", "rq_ctc_lr2.py"), arcname="rq_ctc_lr2.py")

TEMPLATE = r'''import base64, glob, io, os, shutil, subprocess, tarfile, time
os.makedirs("/tmp/ctm/out", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("__BLOB__"))).extractall("/tmp/ctm", filter="data")
os.chdir("/tmp/ctm")
n = 0
for src in glob.glob("/kaggle/input/**/*", recursive=True):
    if os.path.isfile(src) and src.endswith((".pt", ".json")):
        dst = os.path.join("out" if os.path.basename(src).startswith("nR") else ".", os.path.basename(src))
        if not os.path.exists(dst): os.symlink(src, dst); n += 1
print("linked", n, "files;", len(glob.glob("data_*.pt")), "data sets,", glob.glob("out/*"), flush=True)
gpus = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.strip().split("\n")
print(gpus, flush=True)
ARMS = __ARMS__
procs = {}
for i, (arm, args) in enumerate(ARMS.items()):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % len(gpus)), OMP_NUM_THREADS="3")
    procs[arm] = subprocess.Popen(["python", "-u", "stream.py"] + args, stdout=open(f"/kaggle/working/{arm}.log", "w"), stderr=subprocess.STDOUT, env=env)
    time.sleep(90)
shown = {a: 0 for a in ARMS}
while True:
    done = all(p.poll() is not None for p in procs.values())
    for arm in ARMS:
        lines = open(f"/kaggle/working/{arm}.log", errors="replace").read().split("\n")[:-1]
        for l in lines[shown[arm]:]:
            if l.startswith("it ") and int(l.split()[1]) % 500 != 0 and not done: continue
            print(f"[{arm}] " + l[:300], flush=True)
        shown[arm] = len(lines)
    if done: break
    time.sleep(60)
for f in glob.glob("out/*.pt"):
    if not os.path.islink(f): shutil.copy(f, "/kaggle/working/")
print("exit codes", {a: p.returncode for a, p in procs.items()}, flush=True)
'''
script = TEMPLATE.replace("__BLOB__", base64.b64encode(buf.getvalue()).decode()).replace("__ARMS__", json.dumps(arms))
out = os.path.join(here, "kaggle_kernel_" + slug); os.makedirs(out, exist_ok=True)
open(os.path.join(out, "script.py"), "w", encoding="utf8").write(script)
json.dump(dict(id=f"YOUR_KAGGLE_USER/{slug}", title=slug.replace("-", " ").title(), code_file="script.py", language="python", kernel_type="script", is_private=True, enable_gpu=True,
               enable_internet=False, dataset_sources=["YOUR_KAGGLE_USER/chatctm-hear", "YOUR_KAGGLE_USER/chatctm-full"], competition_sources=[], kernel_sources=[]), open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
print("wrote", out, f"({len(script) // 1024} KB, arms {list(arms)})")
