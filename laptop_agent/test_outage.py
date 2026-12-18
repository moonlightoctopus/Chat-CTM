"""Simulated internet outage for the new agent: real subprocesses, a fake relay, and a OneDrive that errors, hangs, or delivers half files."""
import builtins, importlib.util, json, os, shutil, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("agent", os.path.join(HERE, "gpu_agent.py")); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
base = tempfile.mkdtemp(); relay, work = os.path.join(base, "relay"), os.path.join(base, "work")
for d in ("code", "data", "jobs/done", "results"): os.makedirs(os.path.join(relay, d))
g.configure(relay, work); g.POLL = 0.2; g.COPY_EVERY = 1; g.QUICK_FAIL = 0.0
STUB = '''import sys, time, os
name = sys.argv[sys.argv.index("--out") + 1]; secs = float(sys.argv[sys.argv.index("--secs") + 1])
assert open("data.bin", "rb").read() == b"x" * 5000
time.sleep(secs); open(name, "w").write("weights"); print("done", name)
'''
open(os.path.join(relay, "code", "stream.py"), "w").write(STUB); open(os.path.join(relay, "data", "data.bin"), "wb").write(b"x" * 5000)
def job(jid, secs=1.0): json.dump({"action": "stream", "args": ["--out", f"out/{jid}.pt", "--secs", str(secs)]}, open(os.path.join(relay, "jobs", jid + ".json"), "w"))
ok = lambda cond, what: (print(("PASS " if cond else "FAIL ") + what), cond or sys.exit(1))

# ---- the cloud: 'online', 'errors' (every OneDrive read fails), 'hang' (every OneDrive read blocks until the network returns)
NET = {"mode": "online"}; _open, _copy, _stat, _listdir = builtins.open, shutil.copyfile, os.stat, os.listdir
def gate(p):
    if str(p).startswith(relay) and threading.current_thread().name == "syncer":
        if NET["mode"] == "errors": raise OSError(22, "The cloud operation was unsuccessful")
        while NET["mode"] == "hang": time.sleep(0.05)
def main_never_reads_relay(p):
    if str(p).startswith(relay) and threading.current_thread().name == "runner": raise AssertionError("the runner touched OneDrive: " + str(p))
def o(p, *a, **k): gate(p); main_never_reads_relay(p); return _open(p, *a, **k)
def c(s, d, *a, **k): gate(s); gate(d); main_never_reads_relay(s); main_never_reads_relay(d); return _copy(s, d, *a, **k)
builtins.open, shutil.copyfile = o, c

stop = threading.Event()
def syncer():
    pushed = {}
    while not stop.is_set(): g.sync_once(pushed); time.sleep(g.POLL)
def runner():
    while not stop.is_set():
        try: g.run_once()
        except AssertionError as e: print("FAIL", e); os._exit(1)
        except Exception as e: g.say("error:", repr(e))
        time.sleep(g.POLL)
def wait(cond, secs=30):
    t = time.time()
    while time.time() - t < secs:
        if cond(): return True
        time.sleep(0.1)
    return False
queued = lambda: sorted(f for f in _listdir(g.QUEUE) if f.endswith(".json"))
done_out = lambda j: os.path.exists(os.path.join(work, "out", j + ".pt"))

for jid in ("a1", "a2", "a3", "a4"): job(jid, 1.5)
g.setup(); threading.Thread(target=syncer, name="syncer", daemon=True).start(); threading.Thread(target=runner, name="runner", daemon=True).start()
ok(wait(lambda: os.path.exists(os.path.join(work, "current.json")) and len(queued()) == 3), "online: first job running, the other three copied to the local queue")
NET["mode"] = "hang"
ok(wait(lambda: all(done_out(j) for j in ("a1", "a2", "a3", "a4")), 40), "OneDrive HANGS: all four jobs still run to the end")
NET["mode"] = "online"
ok(wait(lambda: all(g.rjson(os.path.join(relay, "results", j + ".status.json"), {}).get("state") == "finished" for j in ("a1", "a2", "a3", "a4"))), "back online: all four results arrive in the relay")
ok(wait(lambda: os.path.exists(os.path.join(relay, "results", "a4", "a4.pt")) and os.path.exists(os.path.join(relay, "results", "a4.log.tail.txt"))), "back online: checkpoint and log arrive")
ok(wait(lambda: sorted(_listdir(os.path.join(relay, "jobs", "done"))) == ["a1.json", "a2.json", "a3.json", "a4.json"] and not [f for f in _listdir(g.JOBS) if f.endswith(".json")]), "job files moved to done/, none run twice")

for jid in ("b1", "b2"): job(jid, 1.5)
ok(wait(lambda: len(queued()) >= 1), "second batch queued locally")
NET["mode"] = "errors"
ok(wait(lambda: done_out("b1") and done_out("b2"), 30), "OneDrive ERRORS on every read: queued jobs still run")
# new code arrives broken / half downloaded while 'offline-ish'
NET["mode"] = "online"; time.sleep(1)
_open(os.path.join(relay, "code", "stream.py"), "w").write("import sys\ndef broken(:\n"); job("c1", 0.5); time.sleep(2)
ok(_open(os.path.join(work, "stream.py")).read() == STUB and not done_out("c1") and "c1.json" not in queued(), "a broken/half code file is NOT installed, and the new job waits instead of running on it")
_open(os.path.join(relay, "code", "stream.py"), "w").write(STUB + "# fixed\n")
ok(wait(lambda: done_out("c1")), "once the code file is whole again the job runs")
# cancel a queued job
job("d1", 3); job("d2", 1); ok(wait(lambda: "d2.json" in queued()), "d2 waiting"); os.remove(os.path.join(relay, "jobs", "d2.json"))
ok(wait(lambda: "d2.json" not in queued()) and wait(lambda: done_out("d1")) and not done_out("d2"), "removing a waiting job from jobs/ cancels it")
# cut off in the middle (reboot): the same job runs again at the next start
job("e1", 4); ok(wait(lambda: g.cur is not None and g.cur["id"] == "e1"), "e1 running"); stop.set(); time.sleep(1.0); g.proc.kill(); g.proc.wait(); g.proc, g.cur = None, None
g.setup(); ok("e1.json" in queued(), "after a 'reboot' the cut-off job is back in the local queue (even with OneDrive unreachable)")
stop.clear(); NET["mode"] = "errors"
threading.Thread(target=syncer, name="syncer", daemon=True).start(); threading.Thread(target=runner, name="runner", daemon=True).start()
ok(wait(lambda: done_out("e1"), 30), "and it runs while offline")
NET["mode"] = "online"; ok(wait(lambda: g.rjson(os.path.join(relay, "results", "e1.status.json"), {}).get("state") == "finished"), "its result arrives later")
# three instant failures -> pause instead of draining the queue
g.QUICK_FAIL = 30; g.PAUSE = 60
for jid in ("f1", "f2", "f3", "f4", "f5"): json.dump({"action": "stream", "args": ["--out", "out/x.pt", "--secs", "oops"]}, open(os.path.join(relay, "jobs", jid + ".json"), "w"))
ok(wait(lambda: g.paused_until > time.time(), 30), "three jobs dying at once pause the queue"); time.sleep(1.5)
ok(len([f for f in queued() if f.startswith("f")]) == 2, "the remaining two are kept, not burned")
stop.set(); print("ALL PASSED")
