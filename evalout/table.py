"""python evalout/table.py logs... : one column per finished run, one row per test (from the MATH / FITNESS lines)."""
import os, re, sys
rows = ["chat", "mathh2", "und_col", "und_who", "und_yn", "und_say", "und_new", "und_pick", "und_farcol", "und_farwho", "und_faryn", "und_farme", "farcol~", "farme~", "hear-ctc"]
cols = []
for p in sys.argv[1:]:
    t = open(p, encoding="utf8", errors="replace").read(); v = {}
    m = re.findall(r"^FITNESS exact ([\d.]+)", t, re.M); v["chat"] = m[-1] if m else None
    for name, ex, sim, rest in re.findall(r"^MATH data_(\S+?)\.pt: exact ([\d.]+) match ([\d.]+)(.*)$", t, re.M):
        v[name] = ex
        f = re.search(r"final answer right ([\d.]+)", rest)
        if name == "mathh2" and f: v[name] = f.group(1)
        if name == "und_farcol": v["farcol~"] = sim
        if name == "und_farme": v["farme~"] = sim
    h = re.findall(r"hear-ctc ([\d.]+)", t); v["hear-ctc"] = "%.3f" % (sum(map(float, h[-20:])) / len(h[-20:])) if h else None
    if v.get("chat") or v.get("und_col"): cols.append((os.path.basename(p).split(".")[0].replace("450608_", "").replace("450609_", ""), v))
print("%-11s" % "test" + "".join("%7s" % c[:6] for c, _ in cols))
for r in rows: print("%-11s" % r + "".join("%7s" % ((lambda x: ("%.3f" % float(x))[:6] if x else "-")(v.get(r))) for _, v in cols))
