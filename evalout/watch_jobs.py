"""print one line whenever a relay job's state changes; exit when the last watched job has ended.   python evalout/watch_jobs.py job1 job2 ..."""
import json, os, sys, time
RES = r"C:\Users\neilb\OneDrive\ChatCTM_relay\results"
names = sys.argv[1:]; seen = {}
t_end = time.time() + 1750
while time.time() < t_end:
    for n in names:
        p = os.path.join(RES, n + ".status.json")
        if not os.path.isfile(p): continue
        try: d = json.load(open(p))
        except Exception: continue
        st = f"{d.get('state')} rc={d.get('returncode', '')}"
        if seen.get(n) != st: seen[n] = st; print(time.strftime("%H:%M:%S"), n, "->", st, flush=True)
    last = seen.get(names[-1], "")
    if last.startswith(("finished", "failed", "stopped")): break
    time.sleep(15)
