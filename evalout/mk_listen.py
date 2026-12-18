"""M1 = the repeating-only run (450607_0Echo, same start, same data, same seed, 60 min) + --listen.  python evalout/mk_listen.py [--write]"""
import json, os, shutil, sys
sys.path.insert(0, ".")
import mkchain_night as N

R = r"C:\Users\neilb\OneDrive\ChatCTM_relay"
a = json.load(open(R + r"\jobs\done\450607_0Echo.json"))["args"]
a[a.index("--out") + 1] = "out/nM2r.pt"
job = dict(action="stream", args=a + ["--listen"])
N.check("450607_0M1", job["args"]); print(len(job["args"]), "args |", " ".join(job["args"]))
if "--write" in sys.argv:
    for f in ("pipes.py", "stream.py", "listen_mem.py"): shutil.copy2(f, os.path.join(R, "code", f))
    json.dump(job, open(os.path.join(R, "jobs", "450607_0M2.json"), "w")); print("code pushed, job queued")
