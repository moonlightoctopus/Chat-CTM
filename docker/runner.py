#!/usr/bin/env python3
"""The laptop's job runner, inside the container.  Practice data and starting models are read from the /data mount (data_*.pt, pilot/*.pt).
Everything that changes lives in the /ctm mount, in one folder per run: /ctm/<date>-<hhmmss>/ (queue, done, failed, logs, out, runner.log).
A new container starts a new run; a restarted one continues its own. CTM_RUN=<folder name> makes a new container continue an old run.
Jobs run one after another in name order; a job stays in queue/ until it finishes, so after a restart it resumes from its autosave.
A job is {"action": "stream", "args": [...]}: drop a new .json into the run's queue and it is picked up.
python runner.py --check     only reports whether the files, the GPU and its kernels are ready: trains nothing, writes nothing"""
import glob, json, os, shutil, subprocess, sys, sysconfig, time

APP = os.environ.get("CTM_APP", "/app"); ROOT = os.environ.get("CTM", "/ctm"); DATA = os.environ.get("CTM_DATA", "/data"); RUN = APP + "/run"
H = None              # the folder of this run, set by prepare()
FILE_ARGS = ("--data", "--data2", "--test_data", "--recall", "--recall_test", "--math_test", "--cot", "--ops_map", "--recipe")


def has(path):
    return os.path.isfile(path) and os.path.getsize(path) > 0           # an interrupted copy leaves empty files


def missing_files(args):
    """the files a job reads that are neither in the image nor in the data folder"""
    names = {n for k in FILE_ARGS if k in args for n in args[args.index(k) + 1].split(",")}
    return sorted(n for n in names if not has(f"{RUN}/{n}") and not has(f"{DATA}/{n}"))


def check():
    """what the jobs in the image still lack; a job may start from a model that an earlier job makes"""
    lack, made = set(), set()
    for f in sorted(glob.glob(APP + "/seed/queue/*.json")):
        with open(f) as fh: a = json.load(fh)["args"]
        init = a[a.index("--init") + 1]
        lack.update(missing_files(a))
        if init not in made and not has(f"{DATA}/pilot/{os.path.basename(init)}"): lack.add("pilot/" + os.path.basename(init))
        made.add(a[a.index("--out") + 1])
    return sorted(lack)


def run_folder():
    """the folder of this run; its name is kept inside the container, so a restart finds it again"""
    note = APP + "/run_name"
    if not has(note):
        with open(note, "w") as f: f.write(os.environ.get("CTM_RUN") or time.strftime("%Y-%m-%d-%H%M%S"))
    with open(note) as f: return f"{ROOT}/{f.read().strip()}"


def give_to_owner(h):
    """the container runs as root: hand the run's folders to whoever owns the output folder, so jobs can be added over the share"""
    if not hasattr(os, "chown"): return
    o = os.stat(ROOT)
    for d in (h, *(f"{h}/{n}" for n in ("queue", "done", "failed", "logs", "out"))): os.chown(d, o.st_uid, o.st_gid)


def prepare():
    """sets up this run's folder and returns it; the starting models and the queued jobs are copied in only once"""
    global H
    H = run_folder()
    for d in ("queue", "done", "failed", "logs", "out"): os.makedirs(f"{H}/{d}", exist_ok=True)
    give_to_owner(H)
    for f in glob.glob(DATA + "/*.pt"):
        link = f"{RUN}/{os.path.basename(f)}"
        if not os.path.lexists(link): os.symlink(f, link)
    if os.path.lexists(RUN + "/out"): os.remove(RUN + "/out")
    os.symlink(H + "/out", RUN + "/out")                                   # where the jobs read and write models
    mark = H + "/.seeded"
    if os.path.exists(mark): return H
    for f in glob.glob(DATA + "/pilot/*.pt"): shutil.copy(f, H + "/out/")
    for f in glob.glob(APP + "/seed/queue/*.json"): shutil.copy(f, H + "/queue/")
    open(mark, "w").close()
    return H


def say(*a):
    line = time.strftime("%F %T ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(H + "/runner.log", "a") as f: f.write(line + "\n")


def gpu_ready():
    return shutil.which("nvidia-smi") is not None and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0


def gpu_env(site=sysconfig.get_paths()["purelib"]):
    """the environment of a training process: ca_persistent.py looks for the GPU kernel compiler along PATH"""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    libs = sorted(glob.glob(site + "/nvidia/*/lib/libnvrtc.so*"))           # cuda_nvrtc/lib (CUDA 12) or cu13/lib (CUDA 13)
    if libs:
        d = os.path.dirname(libs[-1])
        env["PATH"] = d + ":" + env.get("PATH", "/usr/bin:/bin"); env["LD_LIBRARY_PATH"] = d
    return env


def kernel_error():
    """compiles and loads the first job's GPU kernels; returns the error, or None"""
    with open(sorted(glob.glob(APP + "/seed/queue/*.json"))[0]) as f: a = json.load(f)["args"]
    c, g, ver, flags = (a[a.index(k) + 1] for k in ("--ca_c", "--ca_g", "--fast_impl", "--pmath"))
    code = f"import pipes_fast4; pipes_fast4.load4({int(c)}, {int(g)}, {flags!r}, ver={int(ver)})"
    r = subprocess.run([sys.executable, "-c", code], cwd=RUN, env=gpu_env(), capture_output=True, text=True)
    return r.stderr.strip()[-1500:] or f"exit {r.returncode}" if r.returncode else None


def report():
    lack, gpu = check(), gpu_ready()
    print("files:", "MISSING or empty: " + " ".join(lack) if lack else "all present")
    print("GPU:", "visible" if gpu else "NOT visible")
    err = kernel_error() if gpu else "not tried without a GPU"
    print("GPU kernels:", "FAILED: " + err if err else "compile and load")
    return 1 if lack or err else 0


def main():
    lack = check()
    if lack: sys.exit(f"missing or empty in {DATA}: " + " ".join(lack))
    prepare()
    env = gpu_env()
    fails = {}; waiting = None
    say("runner started, results in", os.path.basename(H))
    while True:
        jobs = sorted(glob.glob(H + "/queue/*.json"))
        why = "no jobs" if not jobs else None if gpu_ready() else "no GPU visible (start the container with --gpus all)"
        if why:
            if waiting != why: say("waiting: " + why); waiting = why
            time.sleep(30); continue
        waiting = None; job = jobs[0]; name = os.path.basename(job)[:-5]
        with open(job) as fh: args = json.load(fh)["args"]
        t0 = time.time(); say("started", name)
        with open(f"{H}/logs/{name}.log", "a") as log:
            rc = subprocess.call([sys.executable, "stream.py"] + args, cwd=RUN, stdout=log, stderr=subprocess.STDOUT, env=env)
        say("finished", name, "rc", rc, f"after {(time.time() - t0) / 60:.0f} min")
        if rc == 0: os.replace(job, f"{H}/done/{name}.json"); continue
        fails[name] = fails.get(name, 0) + 1
        if fails[name] >= 3: os.replace(job, f"{H}/failed/{name}.json"); say("gave up on", name)
        else: time.sleep(30)


if __name__ == "__main__":
    sys.exit(report() if "--check" in sys.argv[1:] else main())
