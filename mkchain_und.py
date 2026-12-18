"""python mkchain_und.py [--write] : the UNDERSTANDING chain (2026-12-06 evening; user: "whatever makes it better ... it does need a good understanding of what it is doing").

U jobs = the T line job (evalout/job_template_t4q.json) + the understanding school data_und.pt (listed twice = ~36% of practice; build_und.py) at lr 4e-4, scored after each job on
never-practised sentences (data_und_*.pt).  U1 starts from nA1 (best model), each U job continues the previous one.  They REPLACE the lr 4e-4 chain B; chain A (lr 2e-4, no
understanding school) stays queued between them as the fallback.  --write: writes the U jobs, removes the unstarted B jobs and F2."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mkchain_night import setv, drop, check, R
import mkchain_night2 as n2

TESTS = "data_mathu.pt,data_mathh.pt,data_mathh2.pt,data_und_col.pt,data_und_who.pt,data_und_yn.pt,data_und_say.pt,data_und_new.pt,data_und_pick.pt"
PRACTICE = "data_p18.pt,data_p19.pt,data_p20.pt,data_math.pt,data_math2.pt,data_und.pt,data_und.pt"


def make(name, init, out, minutes, seed):
    a = list(n2.T)
    drop(a, "--grow_motor")
    setv(a, "--init", init); setv(a, "--out", out); setv(a, "--seed", str(seed)); setv(a, "--recipe", "rq_ctc_lr4.py"); setv(a, "--data2", PRACTICE); setv(a, "--math_test", TESTS)
    if "--minutes" in a: setv(a, "--minutes", str(minutes))
    else: a += ["--minutes", str(minutes)]
    check(name, a)
    return a


JOBS = [("450602u_U1", "out/nA1.pt", "out/nU1.pt", 150, 4631), ("450604_U2", "out/nU1.pt", "out/nU2.pt", 150, 4632), ("450606_U3", "out/nU2.pt", "out/nU3.pt", 150, 4633),
        ("450608_U4", "out/nU3.pt", "out/nU4.pt", 150, 4634), ("450614_UF", "out/nA1.pt", "out/nUF.pt", 150, 4635)]      # UF: fixed start, in case the chain broke
REMOVE = ["450604_B2", "450606_B3", "450608_B4", "450610_B5", "450612_B6", "450614_F2"]

if __name__ == "__main__":
    write = "--write" in sys.argv
    for name, init, out, minutes, seed in JOBS:
        a = make(name, init, out, minutes, seed)
        if write: json.dump(dict(action="stream", args=a), open(os.path.join(R, name + ".json"), "w"))
        print(f"{name:12s} init {init:12s} out {out:12s} {minutes} min seed {seed} args {len(a)}" + ("  <- written" if write else ""))
    for name in REMOVE:
        p = os.path.join(R, name + ".json")
        if write and os.path.isfile(p): os.remove(p); print("removed unstarted job", name)
