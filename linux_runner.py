#!/usr/bin/env python3
"""Runs the training jobs in ~/ctm/queue one after another on the Linux laptop (replaces the Windows relay agent; the PC reaches the laptop over SSH).
A job is {"action": "stream", "args": [...]}.  It stays in queue/ until it finishes, so after a reboot the same command resumes from its autosave.
Finished jobs move to done/, jobs that keep failing to failed/.  Started at boot from the user's crontab."""
import fcntl, glob, json, os, shutil, subprocess, sys, time

H = os.path.expanduser("~/ctm"); RUN = H + "/run"; PY = H + "/venv/bin/python"
lock = open(H + "/runner.lock", "w")
try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError: sys.exit("runner already running")
env = dict(os.environ, PYTHONUNBUFFERED="1")
for d in glob.glob(H + "/venv/lib/python*/site-packages/nvidia/cuda_nvrtc/lib"):          # the kernel compiler (ca_persistent.py looks along PATH)
    env["PATH"] = d + ":" + env.get("PATH", "/usr/bin:/bin"); env["LD_LIBRARY_PATH"] = d


def say(*a): print(time.strftime("%F %T"), *a, flush=True)


def gpu_ready():
    return shutil.which("nvidia-smi") is not None and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0


fails = {}; waiting = False
say("runner started")
while True:
    jobs = sorted(glob.glob(H + "/queue/*.json"))
    if not jobs or not gpu_ready():
        if not waiting: say("waiting: " + ("no jobs" if not jobs else "no NVIDIA driver")); waiting = True
        time.sleep(60); continue
    waiting = False; job = jobs[0]; name = os.path.basename(job)[:-5]
    args = json.load(open(job))["args"]; t0 = time.time(); say("started", name)
    with open(f"{H}/logs/{name}.log", "a") as log:
        rc = subprocess.call([PY, "stream.py"] + args, cwd=RUN, stdout=log, stderr=subprocess.STDOUT, env=env)
    say("finished", name, "rc", rc, f"after {(time.time() - t0) / 60:.0f} min")
    if rc == 0: os.rename(job, f"{H}/done/{name}.json"); continue
    fails[name] = fails.get(name, 0) + 1
    if fails[name] >= 3: os.rename(job, f"{H}/failed/{name}.json"); say("gave up on", name)
    else: time.sleep(60)
