"""WIDE-VOCABULARY chain (2026-12-07 afternoon).  W jobs = the M job with the new school data_und2 (listed twice) instead of one copy of data_und, tests on never-heard words,
and TWO looks (--look2).  P jobs = exactly the same with one look (--listen): the control that says whether the second look matters.
H jobs = W plus the HEARING AREA (--area; starts from data/hear_pre.pt when the checkpoint has none).
Y jobs = H, but yes/no is answered as "<the looked-up value> yes|no" (build_cot_yn.py).
python evalout/mk_w.py name init out minutes W|P|H|Y [--write]"""
import json, os, subprocess, sys
sys.path.insert(0, ".")
import mkchain_und as U
from mkchain_night import setv, drop, check, R

PRACTICE = "data_p18.pt,data_p19.pt,data_p20.pt,data_math.pt,data_math2.pt,data_und.pt,data_und2.pt,data_und2.pt,data_und_words.pt"
TESTS = U.TESTS + ",data_und_farcol.pt,data_und_farwho.pt,data_und_faryn.pt,data_und_farme.pt"


def make(name, init, out, minutes, kind):
    a = U.make(name, init, out, minutes, 1)
    setv(a, "--recipe", "rq_ctc_lr2.py"); setv(a, "--data2", PRACTICE); setv(a, "--math_test", TESTS); drop(a, "--seed")
    a += ["--inner", "--look2" if kind in ("W", "H", "Y") else "--listen"] + (["--area"] if kind in ("H", "Y") else [])
    if kind == "Y": setv(a, "--cot", "cot_map_t4y.json")
    check(name, a); return a


if __name__ == "__main__":
    name, init, out, minutes, kind = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    a = make(name, init, out, minutes, kind); print(name, init, "->", out, minutes, "min", kind, "|", len(a), "args")
    if "--write" in sys.argv: json.dump(dict(action="stream", args=a), open(os.path.join(R, name + ".json"), "w")); print("queued", name)
