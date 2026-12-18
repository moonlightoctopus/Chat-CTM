"""python mkchain.py : (re)write the queued overnight jobs from evalout/job_template.json.   Edit PLAN below; run; the jobs appear in the relay's jobs folder.
Each job continues from the previous job's output (out/<name>.pt on the laptop)."""
import json, os, sys
R = r"C:\Users\neilb\OneDrive\ChatCTM_relay\jobs"
T = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "evalout", "job_template.json")))["args"]


def setv(a, key, val):
    if key in a: a[a.index(key) + 1] = val
    else: a += [key, val]


def drop(a, key, n=1):
    while key in a: i = a.index(key); del a[i:i + 1 + n]


def make(name, init, out, minutes, seed, data="data_p17r.pt", data2=None, data2_n=0, data2_tags="v0", kind_mod=None, recipe="rq_seed.py", flags=(), extra=()):
    a = list(T)
    setv(a, "--init", init); setv(a, "--out", out); setv(a, "--minutes", str(minutes)); setv(a, "--seed", str(seed)); setv(a, "--data", data); setv(a, "--recipe", recipe)
    for k in ("--data2", "--data2_n", "--data2_tags", "--kind_mod"): drop(a, k)
    if data2: setv(a, "--data2", data2); setv(a, "--data2_tags", data2_tags); (setv(a, "--data2_n", str(data2_n)) if data2_n else None)
    if kind_mod: setv(a, "--kind_mod", kind_mod)
    a += list(flags) + list(extra)
    json.dump(dict(action="stream", args=a), open(os.path.join(R, name + ".json"), "w")); return a


if __name__ == "__main__":
    print("edit PLAN in this file, then call make(...) for each job")
