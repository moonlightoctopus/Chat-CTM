"""python mkchain_night2.py [--write] : the chain for the night of 2026-12-06 -> 12-07 (internet off 23:00-05:00, so everything is queued before 22:45), built from evalout/job_template_t4q.json = the T4q job (the T line).

Two INDEPENDENT chains that alternate job by job (a crash stops only its own chain; the other keeps the laptop busy):
  A = lr 2e-4 (recipe rq_ctc_lr2.py; the T line at 1e-3 diverged on restart: A1 speak-ce .04 -> .4)
  B = the same with a lower learning rate (recipe rq_ctc_lr4.py, lr 4e-4): chained jobs restart the cosine from this value, 1e-3 disturbed a trained model in the 10^3 pilot
Both start from out/q3T4m.pt (the output of the T4q job) and every job continues from the output of the previous job of ITS chain.  The last two jobs (F1, F2) start from a FIXED checkpoint,
so a broken chain cannot leave the laptop idle at the end.  The speech area is already 1024 wide after the T4q job: --grow_motor 512 is dropped.  All checkpoints stay on the laptop; the relay keeps one .pt (+ .auto) per job."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mkchain_night import setv, drop, check, R

T = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "evalout", "job_template_t4q.json")))["args"]


def make(name, init, out, minutes, seed, recipe):
    a = list(T)
    drop(a, "--grow_motor")                                           # the init already has the 1024-unit speech area
    setv(a, "--init", init); setv(a, "--out", out); setv(a, "--seed", str(seed)); setv(a, "--recipe", recipe)
    if "--minutes" in a: setv(a, "--minutes", str(minutes))
    else: a += ["--minutes", str(minutes)]
    check(name, a)
    return a


def plan(minutes=90, rounds=6, start="out/q3T4m.pt", seed0=4600):
    jobs = []; prev = {"A": start, "B": start}; rec = {"A": "rq_ctc_lr2.py", "B": "rq_ctc_lr4.py"}; k = 0
    for i in range(1, rounds + 1):
        for ch in ("A", "B"):
            k += 1; name = f"4506{k:02d}_{ch}{i}"; out = f"out/n{ch}{i}.pt"
            jobs.append((name, make(name, prev[ch], out, minutes, seed0 + 10 * i + (0 if ch == "A" else 1), rec[ch]))); prev[ch] = out
    for j, ch in ((1, "A"), (2, "B")):
        k += 1; name = f"4506{k:02d}_F{j}"
        jobs.append((name, make(name, start, f"out/nF{j}.pt", minutes, seed0 + 90 + j, rec[ch])))
    return jobs


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true"); ap.add_argument("--minutes", type=int, default=90); ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--skip", type=int, default=0, help="do not rewrite the first N jobs (the laptop has taken them: a rewritten file would run twice)")
    a_ = ap.parse_args()
    jobs = plan(a_.minutes, a_.rounds); tot = 0
    for i, (name, a) in enumerate(jobs):
        g = lambda k: a[a.index(k) + 1] if k in a else "-"
        mark = ""
        if a_.write and i >= a_.skip: json.dump(dict(action="stream", args=a), open(os.path.join(R, name + ".json"), "w")); mark = "  <- written"
        tot += int(g("--minutes"))
        print(f"{i:2d} {name:12s} init {g('--init'):14s} out {g('--out'):12s} {g('--minutes'):>3s} min seed {g('--seed')} recipe {g('--recipe')} args {len(a)}{mark}")
    print(f"{len(jobs)} jobs, {tot} min = {tot / 60:.1f} h of training (+ ~4 min start-up each = {tot / 60 + 4 * len(jobs) / 60:.1f} h)")
