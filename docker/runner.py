#!/usr/bin/env python3
"""The laptop's job runner, inside the container.  Everything that changes lives in the /ctm volume (queue, done, failed, logs, out), so it survives the container.
Jobs run one after another in name order; a job stays in queue/ until it finishes, so after a restart it resumes from its autosave.
A job is {"action": "stream", "args": [...]}: drop a new .json into /ctm/queue and it is picked up."""
import glob, json, os, shutil, subprocess, sys, sysconfig, time

APP = "/app"; H = os.environ.get("CTM", "/ctm"); RUN = APP + "/run"
for d in ("queue", "done", "failed", "logs", "out"): os.makedirs(f"{H}/{d}", exist_ok=True)


def seed_volume():
    """first start only: the starting models and the queued jobs go into the volume"""
    mark = H + "/.seeded"
    if os.path.exists(mark): return
    for f in glob.glob(APP + "/seed/out/*.pt"): shutil.copy(f, H + "/out/")
    for f in glob.glob(APP + "/seed/queue/*.json"): shutil.copy(f, H + "/queue/")
    open(mark, "w").close()


def say(*a):
    line = time.strftime("%F %T ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(H + "/runner.log", "a") as f: f.write(line + "\n")


def gpu_ready():
    return shutil.which("nvidia-smi") is not None and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0


seed_volume()
env = dict(os.environ, PYTHONUNBUFFERED="1")
site = sysconfig.get_paths()["purelib"]
libs = glob.glob(site + "/nvidia/cuda_nvrtc/lib")                       # the GPU kernel compiler (ca_persistent.py looks along PATH)
if libs:
    env["PATH"] = libs[0] + ":" + env.get("PATH", "/usr/bin:/bin"); env["LD_LIBRARY_PATH"] = libs[0]
fails = {}; waiting = None
say("runner started")
while True:
    jobs = sorted(glob.glob(H + "/queue/*.json"))
    why = "no jobs" if not jobs else None if gpu_ready() else "no GPU visible (start the container with --gpus all)"
    if why:
        if waiting != why: say("waiting: " + why); waiting = why
        time.sleep(30); continue
    waiting = None; job = jobs[0]; name = os.path.basename(job)[:-5]
    args = json.load(open(job))["args"]; t0 = time.time(); say("started", name)
    with open(f"{H}/logs/{name}.log", "a") as log:
        rc = subprocess.call([sys.executable, "stream.py"] + args, cwd=RUN, stdout=log, stderr=subprocess.STDOUT, env=env)
    say("finished", name, "rc", rc, f"after {(time.time() - t0) / 60:.0f} min")
    if rc == 0: os.replace(job, f"{H}/done/{name}.json"); continue
    fails[name] = fails.get(name, 0) + 1
    if fails[name] >= 3: os.replace(job, f"{H}/failed/{name}.json"); say("gave up on", name)
    else: time.sleep(30)
