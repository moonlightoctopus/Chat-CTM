"""Build a self-contained Kaggle script kernel (code bundled inside) and its metadata.
   python make_kaggle.py <slug-owner> "<train args>"        then:  kaggle kernels push -p kaggle_kernel"""
import base64, io, json, os, sys, tarfile

owner = sys.argv[1]
train_args = sys.argv[2] if len(sys.argv) > 2 else "--n 1024 --bs 32 --iters 1500 --geo --ckpt --eval_every 250"
data_flag = sys.argv[3] if len(sys.argv) > 3 else "--toy"            # --toy or --synth
slug = sys.argv[4] if len(sys.argv) > 4 else "chatctm-train"
extra_ds = sys.argv[5] if len(sys.argv) > 5 else None
trainer = sys.argv[6] if len(sys.argv) > 6 else "train_chat.py"      # or train_dev.py (staged developmental training)      # e.g. YOUR_KAGGLE_USER/chatctm-sapi-v2 (holds data_sapi2.pt)
max_min = int(sys.argv[7]) if len(sys.argv) > 7 else 90                  # hard wall-clock cap: the run kills itself (the CLI cannot cancel a kernel)
FILES = ["ctm.py", "data_pipeline.py", "build_data.py", "toy_chat.py", "chat_synth.py", "chat_synth2.py", "chat_synth3.py", "chat_synth4.py", "chat_synth5.py", "chat_synth6.py", "train_chat.py", "train_dev.py", "train_comp.py", "chat_synth7.py", "chat_synth8.py", "chat_synth10.py", "chat_synth11.py", "chat_synth13.py", "chat_synth14.py", "grid.py", "online.py", "stream.py", "ca.py", "chat_synth12.py", "chat_synth15.py"]
here = os.path.dirname(os.path.abspath(__file__))

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    for f in FILES: t.add(os.path.join(here, f), arcname=f)
    if os.environ.get("INIT_FILE"): t.add(os.environ["INIT_FILE"], arcname="init_local.pt")
blob = base64.b64encode(buf.getvalue()).decode()

script = f'''import base64, io, os, subprocess, sys, tarfile, warnings
warnings.filterwarnings("ignore")
os.makedirs("/kaggle/working/ctm", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{blob}"))).extractall("/kaggle/working/ctm", filter="data")
os.chdir("/kaggle/working/ctm")
def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)
sh("nvidia-smi -L")
sh("apt-get install -y espeak-ng > /dev/null 2>&1; which espeak-ng ffmpeg")
sh("python build_data.py {data_flag} --backend espeak --out /kaggle/working/data.pt --wavs /kaggle/working/wav")
sh("rm -rf /kaggle/working/wav")                      # keep the output folder small
WORDS = {trainer!r} == "train_dev.py"
if WORDS:
    sh("python build_data.py --words --many --backend espeak --out /kaggle/working/words.pt --wavs /kaggle/working/wav")
    sh("rm -rf /kaggle/working/wav")
import glob
extra = glob.glob("/kaggle/input/**/data_sapi*.pt", recursive=True) if {extra_ds!r} else []
data = ",".join(["/kaggle/working/data.pt"] + extra)
print("training data:", data, flush=True)
sh("timeout {max_min}m python -u {trainer} " + data + (" --words /kaggle/working/words.pt" if WORDS else "") + " {train_args} --out /kaggle/working/ctm.pt || true")
'''
if trainer == "train_comp.py":          # comprehension-first trainer; single-voice data (made locally with the chat's Windows voice) comes from the dataset
    script = f'''import base64, glob, io, os, subprocess, sys, tarfile, warnings
warnings.filterwarnings("ignore")
os.makedirs("/kaggle/working/ctm", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{blob}"))).extractall("/kaggle/working/ctm", filter="data")
os.chdir("/kaggle/working/ctm")
def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)
sh("nvidia-smi -L")
data = glob.glob("/kaggle/input/**/" + {os.environ.get("DATA_NAME", "data_sapi6.pt")!r}, recursive=True)[0]
words = glob.glob("/kaggle/input/**/" + {os.environ.get("WORDS_NAME", "words_sapi6.pt")!r}, recursive=True)[0]
init = glob.glob("/kaggle/input/**/" + {os.environ.get("INIT_NAME", "init.pt")!r}, recursive=True) if ("--n 512" in {train_args!r} or {os.environ.get("INIT_NAME", "")!r}) else []
if os.path.exists("/kaggle/working/ctm/init_local.pt"): init = ["/kaggle/working/ctm/init_local.pt"]
for e in glob.glob("/kaggle/input/**/exam.pt", recursive=True):
    import shutil; shutil.copy(e, "exam.pt")
print("data:", data, words, "init:", init, flush=True)
sh("timeout {max_min}m python -u train_comp.py " + data + " --words " + words + " {train_args}" + (" --init " + init[0] if init else "") + " --out /kaggle/working/ctm.pt || true")
'''
if trainer == "stream.py":             # the always-on model: data + init from the dataset
    script = f'''import base64, glob, io, os, subprocess, sys, tarfile, warnings
warnings.filterwarnings("ignore")
os.makedirs("/kaggle/working/ctm", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{blob}"))).extractall("/kaggle/working/ctm", filter="data")
os.chdir("/kaggle/working/ctm")
def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)
sh("nvidia-smi -L")
data = glob.glob("/kaggle/input/**/" + {os.environ.get("DATA_NAME", "data_p13r.pt")!r}, recursive=True)[0]
init = glob.glob("/kaggle/input/**/" + {os.environ.get("INIT_NAME", "init_stream.pt")!r}, recursive=True)
test = glob.glob("/kaggle/input/**/" + {os.environ.get("TEST_NAME", "none.pt")!r}, recursive=True)
print("data:", data, "init:", init, "test:", test, flush=True)
sh("timeout {max_min}m python -u stream.py train --data " + data + " {train_args}" + (" --init " + init[0] if init else "") + (" --test_data " + test[0] if test else "") + " --out /kaggle/working/ctm.pt || true")
'''
if trainer == "train_dev.py":          # single-voice data comes from the dataset (made locally with the same Windows voice the chat uses)
    script = f'''import base64, glob, io, os, subprocess, sys, tarfile, warnings
warnings.filterwarnings("ignore")
os.makedirs("/kaggle/working/ctm", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{blob}"))).extractall("/kaggle/working/ctm", filter="data")
os.chdir("/kaggle/working/ctm")
def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)
sh("nvidia-smi -L")
data = glob.glob("/kaggle/input/**/data_sapi3.pt", recursive=True)[0]
words = glob.glob("/kaggle/input/**/words_sapi.pt", recursive=True)[0]
print("data:", data, words, flush=True)
sh("timeout {max_min}m python -u train_dev.py " + data + " --words " + words + " {train_args} --out /kaggle/working/ctm.pt || true")
'''
out = os.path.join(here, "kaggle_kernel_" + slug)
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "script.py"), "w", encoding="utf8").write(script)
meta = dict(id=f"{owner}/{slug}", title=slug.replace("-", " ").title(), code_file="script.py", language="python",
            kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
            dataset_sources=[extra_ds] if extra_ds else [], competition_sources=[], kernel_sources=[])
json.dump(meta, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
print("wrote", out, f"({len(script)//1024} KB script)")
