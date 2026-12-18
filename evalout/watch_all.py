"""python evalout/watch_all.py : one line per EVENT (toy run finished, cot map / p19 built, laptop job state change, Kaggle kernel state change).  Pokes the relay every 2 min so this PC's OneDrive keeps fetching the laptop's changes.  Runs <= 28 min."""
import glob, json, os, re, subprocess, sys, time, datetime
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELAY = r"C:\Users\neilb\OneDrive\ChatCTM_relay"; RES = os.path.join(RELAY, "results")
KAGGLE = [s for s in sys.argv[1:] if s.startswith("chatctm-")] or ["chatctm-iterate11"]
seen, t_end, t_poke, t_kag = {}, time.time() + 28 * 60, 0.0, 0.0
first_sweep = True


def say(key, text):
    if seen.get(key) != text: seen[key] = text; print(time.strftime("%H:%M:%S"), text, flush=True)


while time.time() < t_end:
    if time.time() - t_poke > 120:
        t_poke = time.time()
        try: open(os.path.join(RELAY, "pc_poke.txt"), "w").write(datetime.datetime.now().isoformat())
        except OSError: pass
    for sf in glob.glob(os.path.join(RES, "*.status.json")):
        jid = os.path.basename(sf)[:-12]
        if not jid.startswith("45"): continue
        try: d = json.load(open(sf))
        except Exception: continue
        txt = f"LAPTOP {jid} -> {d.get('state')} rc={d.get('returncode', '')}"
        if first_sweep: seen["job" + jid] = txt
        else: say("job" + jid, txt)
    if time.time() - t_kag > 300:
        t_kag = time.time()
        for s in KAGGLE:
            try:
                r = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "status", "YOUR_KAGGLE_USER/" + s], capture_output=True, text=True, timeout=60, cwd=HERE)
                say("kag" + s, f"KAGGLE {s}: " + (re.findall(r'status "([^"]+)"', r.stdout) or [r.stdout.strip()[:100] or r.stderr.strip()[:100]])[0])
            except Exception as e: say("kag" + s, f"KAGGLE {s}: check failed {e!r}"[:120])
    first_sweep = False; time.sleep(20)
print(time.strftime("%H:%M:%S"), "watch_all expired - re-arm if still needed", flush=True)
