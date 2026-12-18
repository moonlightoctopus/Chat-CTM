"""python mkchain_night.py [--write] : the overnight chain (2026-12-05), built from evalout/job_template.json.   Without --write it only prints the plan.

Two interleaved lines, each job continues from the previous job's output of ITS line (a crashed job only stops its own line):
  C = counting arithmetic + all wordings  (p17r + p18 + math, replies of sums/take-aways/doubles are spoken as a count: --cot cot_map.json)
  P = the same wordings without the math school (plain replies)                                  -> the comparison says what the math costs / buys
Speed flags (verified on the laptop, 2026-12-05): --bs 20 --t_cap 512 --wgrad_stride 4 --cache_cap_gb 4.4  (see AUTOPILOT.md)
"""
import json, os, sys
R = r"C:\Users\neilb\OneDrive\ChatCTM_relay\jobs"
T = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "evalout", "job_template.json")))["args"]


def setv(a, key, val):
    if key in a: a[a.index(key) + 1] = val
    else: a += [key, val]


def drop(a, key, n=1):
    while key in a: i = a.index(key); del a[i:i + 1 + n]


def slim(a):
    """drop arguments that merely repeat the default of stream.py (the agent allows at most 80 arguments): --k 3, --eval_n 24 (eval_every is huge anyway), --data2_tags v0,v1"""
    a = list(a)
    for key, val in (("--k", "3"), ("--eval_n", "24"), ("--data2_tags", "v0,v1")):
        if key in a and a[a.index(key) + 1] == val: i = a.index(key); del a[i:i + 2]
    for key, val in (("--pipe_l", "6"), ("--pipe_mouth", "mean"), ("--threads", "4"), ("--minutes", "60")):          # more arguments that repeat their defaults
        if key in a and a[a.index(key) + 1] == val: i = a.index(key); del a[i:i + 2]
    if "--fast_core" in a and "--ckpt" in a: a.remove("--ckpt")                  # activation checkpointing is only used by the PyTorch path
    if "--fast_core" in a and "--cudnn_bench" in a: a.remove("--cudnn_bench")      # (cuDNN algorithm search is for the convolutions of the PyTorch path; the GRU does not need it)
    if "--splice" in a and "--recipe" in a and a[a.index("--recipe") + 1] in ("rq_seed.py", "rq_ctc.py"):     # these recipes have splice_p = 0: the word bank would be loaded and never used
        i = a.index("--splice"); del a[i:i + 2]
    return a


def check(name, a):
    """the laptop agent REJECTS a job (silently moving on to the next) when it has more than 80 arguments or an argument with a character outside [A-Za-z0-9_.,/-]"""
    import re
    bad = [x for x in a if not re.match(r"^[A-Za-z0-9_.,\-/]+$", x) or ".." in x or x.startswith("/")]
    if len(a) > 79 or bad: raise ValueError(f"{name}: {len(a)} arguments (limit 80), bad: {bad} - drop arguments that equal their default")


def make(name, init, out, minutes, seed, data="data_p17r.pt", data2=None, data2_tags="v0", kind_mod="chat_synth19", recipe="rq_seed.py", bs=20, speed=("--wgrad_stride", "4", "--t_cap", "512", "--cache_cap_gb", "4.4"), extra=(), write=False):
    a = list(T)
    setv(a, "--init", init); setv(a, "--out", out); setv(a, "--minutes", str(minutes)); setv(a, "--seed", str(seed)); setv(a, "--data", data); setv(a, "--recipe", recipe); setv(a, "--bs", str(bs))
    for k in ("--data2", "--data2_n", "--data2_tags", "--kind_mod", "--cot", "--math_test", "--wgrad_stride", "--t_cap", "--cache_cap_gb"): drop(a, k)
    if data2: setv(a, "--data2", data2); setv(a, "--data2_tags", data2_tags)
    if kind_mod: setv(a, "--kind_mod", kind_mod)
    a += list(speed) + list(extra)
    a = slim(a); check(name, a)
    if write: json.dump(dict(action="stream", args=a), open(os.path.join(R, name + ".json"), "w"))
    return a


MATH = ["--cot", "cot_map.json", "--math_test", "data_mathu.pt,data_mathh.pt"]


def plan(write=False, rounds=4, minutes=90, init="out/mp17_0.pt", seed0=4400, math=True, filler=45):
    jobs = []; prevC, prevP = init, init
    for i in range(1, rounds + 1):
        nC, nP = f"out/ncC{i}.pt", f"out/ncP{i}.pt"
        if math: jobs.append((f"44{i}1_C{i}", make(f"44{i}1_C{i}", prevC, nC, minutes, seed0 + 10 * i + 1, data2="data_p18.pt,data_math.pt", data2_tags="v0,v1", extra=MATH, write=write))); prevC = nC
        jobs.append((f"44{i}2_P{i}", make(f"44{i}2_P{i}", prevP, nP, minutes, seed0 + 10 * i + 2, data2="data_p18.pt", data2_tags="v0", write=write))); prevP = nP
    if filler: jobs.append(("4491_F1", make("4491_F1", prevP, "out/ncF1.pt", filler, seed0 + 91, data2="data_p18.pt", data2_tags="v0", write=write)))
    return jobs


def show(name, a):
    g = lambda k: a[a.index(k) + 1] if k in a else "-"
    return f"{name:12s} init {g('--init'):16s} out {g('--out'):16s} {g('--minutes'):>3s} min  seed {g('--seed')}  bs {g('--bs')}  data {g('--data')} + {g('--data2')}  cot {g('--cot')}  wst {g('--wgrad_stride')}  tcap {g('--t_cap')}"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="write the job files into the relay (default: only print the plan)")
    ap.add_argument("--rounds", type=int, default=4); ap.add_argument("--minutes", type=int, default=90); ap.add_argument("--filler", type=int, default=45)
    ap.add_argument("--nomath", action="store_true", help="P line only (no counting-math line)")
    ap.add_argument("--init", default="out/mp17_0.pt"); ap.add_argument("--seed0", type=int, default=4400)
    ap.add_argument("--skip", type=int, default=0, help="do not (re)write the first N jobs: they were already taken by the laptop (a rewritten file would run twice)")
    ap.add_argument("--only", default="", help="write only jobs whose name contains this text (e.g. _C or _P)")
    a_ = ap.parse_args()
    jobs = plan(write=False, rounds=a_.rounds, minutes=a_.minutes, init=a_.init, seed0=a_.seed0, math=not a_.nomath, filler=a_.filler)
    for i, (name, a) in enumerate(jobs):
        mark = ""
        if a_.write and i >= a_.skip and a_.only in name:
            json.dump(dict(action="stream", args=a), open(os.path.join(R, name + ".json"), "w")); mark = "  <- written"
        print(f"{i:2d} {show(name, a)}{mark}")
    print("jobs dir:", R, "" if a_.write else "(dry run: use --write)")
    tot = sum(int(a[a.index("--minutes") + 1]) for _, a in jobs)
    print(f"{len(jobs)} jobs, {tot} min of training = {tot / 60:.1f} h (+ start-up/eval ~3-6 min each)")
