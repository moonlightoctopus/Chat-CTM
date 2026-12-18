"""python evalout/morning_report.py [prefix ...] : one line per finished relay job - minutes, steps, FITNESS (exact/match on the 80 unseen phrasings), TRAINED, MATH, COUNTING.
Default prefixes: 4360 44 (the counting-math experiment and the overnight chain).  Reads results/<job>.log.tail.txt and .status.json from the OneDrive relay."""
import glob, json, os, re, sys
RES = r"C:\Users\neilb\OneDrive\ChatCTM_relay\results"
pre = sys.argv[1:] or ["4360", "44"]
rows = []
for sf in sorted(glob.glob(os.path.join(RES, "*.status.json"))):
    jid = os.path.basename(sf)[:-12]
    if not any(jid.startswith(p) for p in pre): continue
    try: st = json.load(open(sf))
    except Exception: continue
    lf = os.path.join(RES, jid + ".log.tail.txt"); txt = open(lf, errors="replace").read() if os.path.isfile(lf) else ""
    its = re.findall(r"^it\s+(\d+) .*\[([\d.]+) min\]", txt, re.M); last = its[-1] if its else ("?", "?")
    fit = re.findall(r"FITNESS exact ([\d.]+) match ([\d.]+)", txt); tr = re.findall(r"TRAINED phrasings.*exact ([\d.]+) match ([\d.]+)", txt)
    math = re.findall(r"MATH (\S+): exact ([\d.]+) match ([\d.]+)", txt); cnt = re.findall(r"COUNTING[^\n]*", txt)
    print(f"{jid:24s} {st.get('state', '?'):9s} it {last[0]:>6s} at {last[1]:>6s} min | FITNESS {fit[-1][0] + '/' + fit[-1][1] if fit else '-':11s} | TRAINED {tr[-1][0] if tr else '-':6s} | " + " ".join(f"{m[0].replace('data_', '').replace('.pt', '')} {m[1]}" for m in math) + (" | " + cnt[-1].strip()[:160] if cnt else ""))
