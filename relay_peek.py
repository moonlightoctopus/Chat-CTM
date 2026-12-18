"""Look at the laptop relay with FRESH data.   python relay_peek.py [job-name-prefix ...]
This PC's OneDrive only fetches the laptop's changes when something changes locally, so first write a tiny file into the relay, wait, then read."""
import datetime, json, os, re, sys, time
import evolve
relay = evolve.find_relay()
open(os.path.join(relay, "pc_poke.txt"), "w").write(datetime.datetime.now().isoformat()); t0 = datetime.datetime.now(); hb = {}
for _ in range(12):
    time.sleep(10)
    try: hb = json.load(open(os.path.join(relay, "results", "heartbeat.json")))
    except (OSError, ValueError): continue
    if (t0 - datetime.datetime.fromisoformat(hb["time"])).total_seconds() < 60: break
age = (datetime.datetime.now() - datetime.datetime.fromisoformat(hb["time"])).total_seconds() if hb else None
print(f"laptop heartbeat {hb.get('time')} ({age:.0f}s old{'' if age < 120 else ' - STALE: sync lag or laptop offline, look again in a few minutes'}) | running: {hb.get('running')} | gpu: {hb.get('gpu')}" if hb else "no heartbeat file")
print("waiting jobs:", ", ".join(sorted(f[:-5] for f in os.listdir(os.path.join(relay, "jobs")) if f.endswith(".json"))) or "none")
res = os.path.join(relay, "results")
for pre in sys.argv[1:]:
    for f in sorted(os.listdir(res)):
        if f.startswith(pre) and f.endswith(".status.json"):
            n = f[:-12]; s = json.load(open(os.path.join(res, f))); log = os.path.join(res, n + ".log.tail.txt")
            print(f"== {n}: {s.get('state')} started {s.get('started', '')[11:19]} ended {s.get('ended', '')[11:19]}")
            if os.path.isfile(log):
                lines = open(log, encoding="utf8", errors="replace").read().splitlines()
                keep = list(dict.fromkeys(l for l in lines if re.search(r"^(FITNESS|ECHO|PICK|TRAINED|GROWN)|Traceback|Error", l)))
                for l in keep[-8:] or lines[-1:]: print("   " + l[:200])
