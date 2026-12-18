import json, glob
base = r"C:\Users\neilb\OneDrive\ChatCTM_relay\jobs"
for f in sorted(glob.glob(base + r"\*.json")) + glob.glob(base + r"\done\450607_A4s.json"):
    a = json.load(open(f))["args"]
    print(f.split("\\")[-1], {k: a[a.index(k) + 1] for k in ("--init", "--out", "--minutes", "--recipe", "--seed") if k in a}, len(a))
