"""Build a Kaggle kernel that runs SHORT EXPERIMENTS in parallel (one per GPU; Kaggle gives 2 x T4), judges each on all unseen phrasings, and writes a summary.
   python make_kaggle_iter.py <slug> <experiments.json> [dataset=YOUR_KAGGLE_USER/chatctm-iter1]
experiments.json: {"common": "<flags shared by all>", "exps": [{"name": "full", "args": "<extra flags>", "minutes": 75}, ...]}
Experiment i runs on GPU (i mod #GPUs), one after another per GPU.  Needs a dataset holding data_p16r.pt, data_p16u.pt, init_pipes8.pt.
Output files (kaggle kernels output <slug>): <name>.log (training), <name>.pt (final EMA weights), <name>.eval.txt (eval_unseen), results.txt (everything)."""
import base64, glob, io, json, os, sys, tarfile

slug, exps_path = sys.argv[1], sys.argv[2]; dataset = sys.argv[3] if len(sys.argv) > 3 else "YOUR_KAGGLE_USER/chatctm-iter1"
here = os.path.dirname(os.path.abspath(__file__))
FILES = sorted({os.path.basename(p) for p in glob.glob(os.path.join(here, "chat_synth*.py"))} | {
    "ctm.py", "data_pipeline.py", "build_data.py", "toy_chat.py", "train_chat.py", "train_dev.py", "train_comp.py", "grid.py", "online.py", "stream.py", "ca.py", "pipes.py",
    "eval_unseen.py", "eyes_world.py", "exam.py", "chat_check.py", "pipes_fast.py", "pipes_fast3.py", "ca_persistent.py", "fastloss.py", "gru_graph.py"})   # pipes.py imports pipes_fast at module level
FILES = [f for f in FILES if os.path.exists(os.path.join(here, f))]
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    for f in FILES: t.add(os.path.join(here, f), arcname=f)
blob = base64.b64encode(buf.getvalue()).decode()
spec = json.load(open(exps_path))

TEMPLATE = r'''import base64, glob, io, json, os, re, subprocess, sys, tarfile, threading, time, warnings
warnings.filterwarnings("ignore")
os.makedirs("/kaggle/working/ctm", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("__BLOB__"))).extractall("/kaggle/working/ctm", filter="data")
os.chdir("/kaggle/working/ctm")
def find(n):
    r = glob.glob("/kaggle/input/**/" + n, recursive=True); return r[0] if r else None
data, test, init, eyes = find("data_p16r.pt"), find("data_p16u.pt"), find("init_pipes8.pt"), find("data_eyes.pt")
print("data", data, "test", test, "init", init, "eyes", eyes, flush=True)
print(subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout, flush=True)
SPEC = json.loads(r"""__SPEC__""")
COMMON = SPEC["common"].replace("{data}", data).replace("{test}", test).replace("{init}", init).replace("{eyes}", eyes or "")
n_gpu = max(1, int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 1))
R = open("/kaggle/working/results.txt", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); R.write(s + "\n"); R.flush()
# which precision is faster here?  (T4 has no fast bf16; fp16 + loss scaling may or may not help)
def bench(flag):
    r = subprocess.run(f"CUDA_VISIBLE_DEVICES=0 timeout 900 python -u stream.py train {COMMON} {flag} --bench 4 --out /tmp/b.pt", shell=True, capture_output=True, text=True)
    m = re.search(r"BENCH.*?: ([0-9.]+) s per step", r.stdout); return (float(m.group(1)) if m else None), (r.stdout[-400:] + r.stderr[-600:])
res = {}
for flag in ("--amp16", ""):
    t, tail = bench(flag); res[flag] = t; log(f"bench precision '{flag or 'fp32'}': {t} s/step");
    if t is None: log("   failed:", tail.replace(chr(10), " | ")[-500:])
prec = "--amp16" if (res.get("--amp16") and res.get("") and res["--amp16"] < 0.7 * res[""]) else ""     # fp16 only if clearly faster: in round 1-2 it silently killed the answer/kind classifiers and gave NaN from scratch
log("using precision flag:", repr(prec))
def lane(g):
    for e in SPEC["exps"][g::n_gpu]:
        name = e["name"]; t0 = time.time()
        common = COMMON
        if e.get("scratch"): common = common.replace("--init " + init, "")                 # start from random weights
        for tok in e.get("remove", []): common = common.replace(" " + tok + " ", " ")        # e.g. "--pipe_sep" for dense pipes
        args = e["args"].replace("{eyes}", eyes or "")
        cmd = (f"CUDA_VISIBLE_DEVICES={g} timeout {int(e['minutes']) + 12}m python -u stream.py train {common} {prec} {args} --minutes {e['minutes']} --out /kaggle/working/{name}.pt > /kaggle/working/{name}.log 2>&1")
        log(f"[gpu {g}] start {name}: {e['args']} scratch={e.get('scratch', False)} remove={e.get('remove', [])}"); subprocess.run(cmd, shell=True)
        ev = subprocess.run(f"python eval_unseen.py /kaggle/working/{name}.pt {test} v0 --train {data}", shell=True, capture_output=True, text=True)
        txt = ev.stdout + ev.stderr[-500:]; open(f"/kaggle/working/{name}.eval.txt", "w").write(txt)
        tail = [l for l in open(f"/kaggle/working/{name}.log").read().split(chr(10)) if "free-running" in l or l.startswith("it ")][-6:]
        log(f"[gpu {g}] done {name} in {(time.time() - t0) / 60:.0f} min"); log("   last log lines:", " || ".join(x[:170] for x in tail)); log("   " + txt.strip().replace(chr(10), chr(10) + "   "))
ths = [threading.Thread(target=lane, args=(g,)) for g in range(n_gpu)]
[t.start() for t in ths]; [t.join() for t in ths]
log("ALL DONE", time.ctime())
'''
script = TEMPLATE.replace("__BLOB__", blob).replace("__SPEC__", json.dumps(spec))
out = os.path.join(here, "kaggle_kernel_" + slug); os.makedirs(out, exist_ok=True)
open(os.path.join(out, "script.py"), "w", encoding="utf8").write(script)
json.dump(dict(id=f"YOUR_KAGGLE_USER/{slug}", title=slug.replace("-", " ").title(), code_file="script.py", language="python", kernel_type="script", is_private=True, enable_gpu=True,
               enable_internet=False, dataset_sources=[dataset], competition_sources=[], kernel_sources=[]), open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
print("wrote", out, f"({len(script) // 1024} KB script, {len(FILES)} files bundled, {len(spec['exps'])} experiments)")
