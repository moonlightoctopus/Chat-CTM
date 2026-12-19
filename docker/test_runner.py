"""Tests the runner's handling of the mounted data folder, with tiny stand-in files (no torch, GPU or Docker needed).
python docker/test_runner.py"""
import json, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
T = tempfile.mkdtemp()
APP, CTM, DATA = (os.path.join(T, d) for d in ("app", "ctm", "data"))
os.environ.update(CTM_APP=APP, CTM=CTM, CTM_DATA=DATA)
sys.path.insert(0, HERE)
import runner


def put(path, text="x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f: f.write(text)


def job(name, init, out):
    args = ["train", "--init", init, "--data", "data_a.pt", "--data2", "data_b.pt,data_b.pt", "--cot", "map.json", "--out", out]
    put(f"{APP}/seed/queue/{name}.json", json.dumps({"action": "stream", "args": args}))


for layout in ("cuda_nvrtc/lib/libnvrtc.so.12", "cu13/lib/libnvrtc.so.13"):      # torch for CUDA 12, for CUDA 13
    site = tempfile.mkdtemp(); put(f"{site}/nvidia/{layout}"); put(site + "/nvidia/cudnn/lib/libcudnn.so.9")
    env = runner.gpu_env(site); d = os.path.dirname(f"{site}/nvidia/{layout}")
    assert env["PATH"].split(":")[0] == d and env["LD_LIBRARY_PATH"] == d, env["PATH"]
print("ok: the GPU kernel compiler is found in both package layouts")

put(APP + "/run/map.json")
job("j1", "out/m1.pt", "out/m2.pt")
job("j2", "out/m2.pt", "out/m3.pt")                       # starts from the model j1 makes
put(DATA + "/data_a.pt"); put(DATA + "/data_b.pt", "")    # b is there but empty, as after a broken copy
put(DATA + "/._data_a.pt")                                # macOS side file: must be ignored

assert runner.check() == ["data_b.pt", "pilot/m1.pt"], runner.check()
assert not os.path.exists(CTM), "check() must not write"
print("ok: check names the empty file and the missing model, and accepts a model an earlier job makes")

put(DATA + "/data_b.pt"); put(DATA + "/pilot/m1.pt", "model"); put(DATA + "/pilot/._m1.pt")
assert runner.check() == [], runner.check()
print("ok: check passes on a complete folder")

runner.prepare()
assert os.path.realpath(APP + "/run/data_a.pt") == os.path.realpath(DATA + "/data_a.pt")
assert not os.path.lexists(APP + "/run/._data_a.pt") and os.listdir(CTM + "/out") == ["m1.pt"]
assert sorted(os.listdir(CTM + "/queue")) == ["j1.json", "j2.json"]
print("ok: prepare links the data, and copies the models and jobs")

put(CTM + "/out/m1.pt", "trained"); os.remove(CTM + "/queue/j1.json")
runner.prepare()                                          # a container restart
assert open(CTM + "/out/m1.pt").read() == "trained" and os.listdir(CTM + "/queue") == ["j2.json"]
print("ok: a restart keeps trained models and does not queue finished jobs again")
