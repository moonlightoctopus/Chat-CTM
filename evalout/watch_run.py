"""python evalout/watch_run.py [minutes] : follow whatever job the laptop is running (relay heartbeat) - one line when the job changes, and for every new log tail
(they are copied back about every 10 min) the last 'it' line, the last 'gpu' line and any Traceback / Error line.  Pokes the relay so this PC's OneDrive keeps fetching.  Runs <= 28 min."""
import datetime, json, os, re, sys, time
RELAY = r"C:\Users\neilb\OneDrive\ChatCTM_relay"; RES = os.path.join(RELAY, "results")
t_end = time.time() + 60 * min(28, float(sys.argv[1]) if len(sys.argv) > 1 else 28); t_poke = 0; cur = None; last_tail = {}
while time.time() < t_end:
    if time.time() - t_poke > 90:
        t_poke = time.time()
        try: open(os.path.join(RELAY, "pc_poke.txt"), "w").write(datetime.datetime.now().isoformat())
        except OSError: pass
    try: hb = json.load(open(os.path.join(RES, "heartbeat.json")))
    except Exception: hb = {}
    run = hb.get("running")
    if run != cur: cur = run; print(time.strftime("%H:%M:%S"), f"LAPTOP now running: {run}   ({hb.get('gpu', '')[-40:]})", flush=True)
    for jid in {x for x in (run, ) if x}:
        p = os.path.join(RES, jid + ".log.tail.txt")
        if os.path.isfile(p):
            txt = open(p, errors="replace").read(); key = (len(txt), txt[-200:])
            if last_tail.get(jid) != key:
                last_tail[jid] = key; lines = txt.splitlines()
                its = [l for l in lines if l.startswith("it ")]; gpu = [l for l in lines if "gpu (temp" in l]; err = [l for l in lines if re.search(r"Traceback|Error|FITNESS|MATH |COUNTING|TRAINED", l)]
                print(time.strftime("%H:%M:%S"), f"[{jid}] {its[-1][:130] if its else 'no it lines yet'}", flush=True)
                if gpu: print("      ", gpu[-1].strip()[:150], flush=True)
                for l in err[-6:]: print("      >", l.strip()[:200], flush=True)
    time.sleep(30)
print(time.strftime("%H:%M:%S"), "watch_run expired", flush=True)
