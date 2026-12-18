"""ChatCTM laptop agent.  Runs on the GPU laptop; takes jobs from a OneDrive-synced folder and writes results back to it.

It can ONLY run the whitelisted scripts from the synced 'code' folder, with arguments that pass a strict filter, and report system info.
It never runs arbitrary shell commands.  Trust boundary: whoever can write into the OneDrive folder (i.e. your Microsoft account) can make it
run those scripts - keep that account secured (2FA) and do not share the folder.

BUILT TO SURVIVE AN INTERNET OUTAGE:
  * the part that RUNS jobs only ever touches the local work folder (~/ctm_work/run); it never reads or writes the OneDrive folder;
  * a separate background thread (the "syncer") mirrors OneDrive <-> local whenever it can.  If OneDrive errors or hangs, training goes on;
  * code, data and queued jobs are copied to local disk as soon as they appear, atomically (a failed or half download never replaces a good file),
    and a job is only accepted into the local queue after all code and data were copied successfully;
  * a job cut off by a reboot or a closed window is run again at the next start (stream.py resumes from its autosave);
  * Windows is asked not to sleep while the agent runs.

Folder layout in ChatCTM_relay:  code/  data/  jobs/ (finished or started ones move to jobs/done/)  results/ (heartbeat.json, agent.log, <id>.status.json,
<id>.log.tail.txt, <id>/*.pt, info_<id>.txt)
Job file examples:  {"action": "info"}   {"action": "stream", "args": ["train", ...]}   {"action": "stop"}
"""
import datetime, json, os, re, shutil, subprocess, sys, threading, time

LANE = os.environ.get("CTM_LANE", "")                                        # "cpu": a second agent that watches jobs_cpu and hides the GPU from its job
ALLOWED = {"train": "train_comp.py", "exam": "exam.py", "chat": "train_chat.py", "stream": "stream.py"}
ARG_OK = re.compile(r"^[A-Za-z0-9_.,\-/]+$")                                 # no spaces, quotes, ':', '|', '&', ';', '$', backslashes
POLL, COPY_EVERY = 15, 600                                                   # seconds between looks; copy results back every 10 min (fewer OneDrive versions)
QUICK_FAIL, PAUSE = 90, 900                                                  # 3 jobs in a row dying within QUICK_FAIL s -> wait PAUSE s instead of burning the queue
lock = threading.RLock()
proc, cur, fails, paused_until = None, None, 0, 0.0


def configure(relay, work):
    global RELAY, WORK, JOBS, DONE, RESULTS, CODE, DATA, QUEUE, OUTBOX, CURRENT, MOVES
    suffix = "_" + LANE if LANE else ""
    RELAY, WORK = relay, work
    JOBS, RESULTS, CODE, DATA = (os.path.join(RELAY, d) for d in ("jobs" + suffix, "results", "code", "data"))
    DONE = os.path.join(JOBS, "done")
    QUEUE, OUTBOX = os.path.join(WORK, "queue" + suffix), os.path.join(WORK, "outbox" + suffix)
    CURRENT, MOVES = os.path.join(WORK, f"current{suffix}.json"), os.path.join(WORK, f"moves{suffix}.json")


configure(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), os.path.join(os.path.expanduser("~"), "ctm_work", "run"))


def now(): return datetime.datetime.now().isoformat(timespec="seconds")


def wjson(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf8") as f: json.dump(obj, f, indent=1)
    for i in range(20):                                                       # Windows refuses to replace a file someone is reading at that instant
        try: os.replace(tmp, path); return
        except PermissionError:
            if i == 19: raise
            time.sleep(0.1)


def rjson(path, default=None):
    try:
        with open(path, encoding="utf8") as f: return json.load(f)
    except (OSError, ValueError): return default


def say(*a):
    line = " ".join(str(x) for x in (now(),) + a)
    print(line, flush=True)
    try:
        p = os.path.join(OUTBOX, "agent.log")
        if os.path.isfile(p) and os.path.getsize(p) > 400_000:
            with open(p, encoding="utf8", errors="replace") as f: tail = f.readlines()[-1000:]
            with open(p, "w", encoding="utf8") as f: f.writelines(tail)
        with open(p, "a", encoding="utf8") as f: f.write(line + "\n")
    except OSError: pass


def valid_args(args):
    if not isinstance(args, list) or len(args) > 80: return False
    for a in args:
        if not isinstance(a, str) or not ARG_OK.match(a) or ".." in a or a.startswith("/"): return False
    return True


# ------------------------------------------------------------------------------------------------ the syncer: the ONLY code that touches OneDrive
complained = {}


def pull(src, dst):
    """copy one input to local disk, atomically; a download that fails or is incomplete leaves the old local file untouched"""
    tmp = dst + ".part"
    try:
        st = os.stat(src)
        if os.path.exists(dst) and os.path.getsize(dst) == st.st_size and st.st_mtime <= os.path.getmtime(dst) + 1: return True
        shutil.copyfile(src, tmp)
        if os.path.getsize(tmp) != st.st_size: raise OSError("incomplete copy")
        if dst.endswith(".py"):
            with open(tmp, "rb") as f: compile(f.read(), dst, "exec")            # a broken python file is never installed
        os.utime(tmp, (st.st_atime, st.st_mtime)); os.replace(tmp, dst); return True
    except (OSError, SyntaxError, ValueError) as e:
        name = os.path.basename(src)
        if time.time() - complained.get(name, 0) > 600: complained[name] = time.time(); say("(input not ready)", name, repr(e)[:160])
        try: os.remove(tmp)
        except OSError: pass
        return False


def pull_inputs():
    """-> the names of code/data files that are NOT (yet) safely on local disk; None if the folders cannot even be listed"""
    bad = set()
    for src_dir in (CODE, DATA):
        try: names = os.listdir(src_dir)
        except OSError: return None
        for name in names:
            s = os.path.join(src_dir, name)
            if name.endswith(".tmp") or not os.path.isfile(s): continue
            if not pull(s, os.path.join(WORK, name)): bad.add(name)
    return bad


def pull_jobs(bad):
    try: files = [f for f in os.listdir(JOBS) if f.endswith(".json")]
    except OSError: return
    for f in sorted(files):
        with lock:
            moving = f[:-5] in rjson(MOVES, [])                               # already taken; its file just has not been moved to done/ yet
        if moving: continue
        job = rjson(os.path.join(JOBS, f))
        if not isinstance(job, dict): continue                                # half-synced / not downloaded: try again next round
        if job.get("action") in ALLOWED:                                      # never queue work whose code or data is not all here
            if bad is None or any(n.endswith(".py") or n in job.get("args", []) for n in bad): continue
        with lock:
            if f[:-5] in rjson(MOVES, []): continue
            if rjson(os.path.join(QUEUE, f)) != job: wjson(os.path.join(QUEUE, f), job)
    with lock:
        for f in os.listdir(QUEUE):                                           # cancelled on the other side (removed from jobs/) -> drop it here too
            if f.endswith(".json") and f not in files and not (rjson(os.path.join(QUEUE, f), {}) or {}).get("local"): os.remove(os.path.join(QUEUE, f))


def push_moves():
    with lock: ids = rjson(MOVES, [])
    for jid in ids:
        src = os.path.join(JOBS, jid + ".json")
        try:
            if os.path.exists(src): os.makedirs(DONE, exist_ok=True); os.replace(src, os.path.join(DONE, jid + ".json"))
        except OSError: continue
        with lock: wjson(MOVES, [x for x in rjson(MOVES, []) if x != jid])


def push_results(pushed):
    for root, _, names in os.walk(OUTBOX):
        for name in names:
            if name.endswith((".tmp", ".part")): continue
            s = os.path.join(root, name); d = os.path.join(RESULTS, os.path.relpath(s, OUTBOX))
            try:
                key = (os.path.getmtime(s), os.path.getsize(s))
                if pushed.get(s) == key: continue
                os.makedirs(os.path.dirname(d), exist_ok=True); shutil.copyfile(s, d + ".part"); os.replace(d + ".part", d)
                if name.endswith((".pt", ".best")): os.remove(s)
                else: pushed[s] = key
            except OSError: pass                                              # try again next round


def sync_once(pushed):
    for step in (lambda: push_results(pushed), push_moves, lambda: pull_jobs(pull_inputs()), push_moves):
        try: step()
        except Exception as e: say("sync error:", repr(e)[:200])


def syncer():
    pushed = {}
    while True:
        sync_once(pushed); time.sleep(POLL)


# ------------------------------------------------------------------------------------------------ the runner: local disk only
def gpu_line():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:
        return f"nvidia-smi unavailable: {e}"


def info(job_id):
    lines = [f"time {now()}", f"python {sys.version}", f"cwd {WORK}", f"lane {LANE or 'gpu'}"]
    try:
        out = subprocess.run([sys.executable, "-c", "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),"
                              "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"], capture_output=True, text=True, timeout=120)
        lines.append((out.stdout + out.stderr).strip())
    except Exception as e:
        lines.append(f"torch check failed: {e}")
    try: lines.append(subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout)
    except Exception as e: lines.append(f"nvidia-smi: {e}")
    lines.append("work files: " + ", ".join(sorted(os.listdir(WORK))))
    with open(os.path.join(OUTBOX, f"info_{job_id}.txt"), "w", encoding="utf8") as f: f.write("\n".join(lines))


def status(**extra):
    wjson(os.path.join(OUTBOX, f"{cur['id']}.status.json"), dict(kind=cur["kind"], args=cur["args"], started=cur["started"], **extra))


def start(job_id, kind, args):
    global proc, cur
    os.makedirs(os.path.join(WORK, "out"), exist_ok=True)
    log = open(os.path.join(WORK, f"{job_id}.log"), "a", encoding="utf8", errors="replace")   # append: a resumed job keeps its earlier lines
    env = dict(os.environ); env.update({"CUDA_VISIBLE_DEVICES": "-1"} if LANE == "cpu" else {})
    proc = subprocess.Popen([sys.executable, "-u", ALLOWED[kind]] + args, cwd=WORK, stdout=log, stderr=subprocess.STDOUT, env=env)
    log.close()
    cur = dict(id=job_id, kind=kind, args=args, started=now(), copied=0.0, seen={}, t0=time.time())
    status(state="running"); say("started", job_id)


def copy_back(final=False):
    """log tail (and, at the end or for *.best files, this job's checkpoints) -> the local outbox; the syncer takes it from there"""
    try:
        with open(os.path.join(WORK, f"{cur['id']}.log"), encoding="utf8", errors="replace") as f: tail = f.readlines()[-300:]
        with open(os.path.join(OUTBOX, f"{cur['id']}.log.tail.txt"), "w", encoding="utf8") as f: f.writelines(tail)
    except OSError: pass
    out_dir = os.path.join(WORK, "out"); dest = os.path.join(OUTBOX, cur["id"])
    for name in os.listdir(out_dir) if os.path.isdir(out_dir) else []:
        s = os.path.join(out_dir, name)
        if not (final or name.endswith(".best")) or name.endswith((".auto", ".tmp")): continue
        try:
            if os.path.isfile(s) and os.path.getmtime(s) >= cur["t0"] and os.path.getsize(s) < 40_000_000 and cur["seen"].get(name) != os.path.getmtime(s):
                os.makedirs(dest, exist_ok=True); shutil.copyfile(s, os.path.join(dest, name + ".part")); os.replace(os.path.join(dest, name + ".part"), os.path.join(dest, name))
                cur["seen"][name] = os.path.getmtime(s)
        except OSError: pass
    cur["copied"] = time.time()


def poll_process():
    global proc, cur, fails, paused_until
    if proc is None: return
    rc = proc.poll()
    if rc is None:
        if time.time() - cur["copied"] > COPY_EVERY: copy_back()
        return
    copy_back(True); status(state="finished", returncode=rc, ended=now()); say("finished", cur["id"], "rc", rc)
    fails = fails + 1 if (rc != 0 and time.time() - cur["t0"] < QUICK_FAIL) else 0
    if fails >= 3: paused_until = time.time() + PAUSE; fails = 0; say(f"3 jobs in a row failed at once: waiting {PAUSE} s before the next one")
    proc, cur = None, None
    try: os.remove(CURRENT)
    except OSError: pass


def take_job():
    global proc
    with lock:
        for f in sorted(x for x in os.listdir(QUEUE) if x.endswith(".json")):
            path = os.path.join(QUEUE, f); job_id = f[:-5]; job = rjson(path)
            if not isinstance(job, dict): continue
            act = job.get("action")
            if act in ALLOWED and (proc is not None or time.time() < paused_until): continue   # one training/exam job at a time; leave it queued
            runnable = act in ALLOWED and valid_args(job.get("args", []))
            if runnable: wjson(CURRENT, dict(id=job_id, job=job))
            os.remove(path); wjson(MOVES, rjson(MOVES, []) + [job_id])
            if act == "stop":
                if proc is not None:
                    proc.terminate(); time.sleep(3)
                    if proc.poll() is None: proc.kill()
                    say("stopped", cur["id"])
            elif act == "info":
                info(job_id)
            elif runnable:
                start(job_id, act, job["args"])
            else:
                wjson(os.path.join(OUTBOX, f"{job_id}.status.json"), dict(state="rejected", reason="unknown action or arguments failed the filter", job=job)); say("REJECTED", f)
            return


def resume_cut_off():
    """the job that was running when the agent last died goes back to the front of the local queue (at most 3 times)"""
    c = rjson(CURRENT)
    if not c: return
    job = c["job"]; n = job.get("requeued", 0)
    if n < 3:
        job.update(requeued=n + 1, local=True); wjson(os.path.join(QUEUE, c["id"] + ".json"), job); say("was cut off last time, queued again:", c["id"])
    os.remove(CURRENT)


def first_run_requeue():
    """only the very first start of this version: pick up a job the OLD agent left marked 'running' in the shared folder"""
    last = None
    for name in os.listdir(RESULTS):
        if not name.endswith(".status.json"): continue
        done = os.path.join(DONE, name[:-12] + ".json")
        if not os.path.isfile(done): continue
        st = rjson(os.path.join(RESULTS, name))
        if st and st.get("started") and (last is None or st["started"] > last[0]["started"]): last = (st, name[:-12], done)
    if last is None or last[0].get("state") != "running": return
    st, jid, done = last
    if (datetime.datetime.now() - datetime.datetime.fromisoformat(st["started"])).total_seconds() > 48 * 3600: return
    job = rjson(done)
    if not job or job.get("action") != "stream" or job.get("requeued", 0) >= 3: return
    job.update(requeued=job.get("requeued", 0) + 1, local=True); wjson(os.path.join(QUEUE, jid + ".json"), job); say("the old agent left this unfinished, queued again:", jid)


def keep_awake():
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)          # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, only while this process lives
    except Exception as e: say("could not ask Windows to stay awake:", e)


def setup():
    new = not os.path.isdir(os.path.join(WORK, "queue" + ("_" + LANE if LANE else "")))
    for d in (WORK, QUEUE, OUTBOX): os.makedirs(d, exist_ok=True)
    for d in (JOBS, DONE, RESULTS):
        try: os.makedirs(d, exist_ok=True)
        except OSError: pass
    try:
        if new: first_run_requeue()
        resume_cut_off()
    except Exception as e: say("requeue check failed:", repr(e))


def run_once():
    poll_process(); take_job()
    wjson(os.path.join(OUTBOX, "heartbeat" + ("_" + LANE if LANE else "") + ".json"),
          dict(time=now(), running=cur["id"] if cur else None, queued=len([f for f in os.listdir(QUEUE) if f.endswith(".json")]), gpu=gpu_line()))


def main():
    setup(); keep_awake()
    say("ChatCTM agent running (outage-proof).  relay =", RELAY, " work =", WORK)
    try: subprocess.run(["attrib", "+p", "-u", RELAY, "/s", "/d"], capture_output=True, timeout=120)   # keep the whole relay folder downloaded on this device
    except Exception: pass
    threading.Thread(target=syncer, daemon=True).start()
    while True:
        try: run_once()
        except Exception as e: say("error:", repr(e))                      # never die; report and keep going
        time.sleep(POLL)


if __name__ == "__main__":
    main()
