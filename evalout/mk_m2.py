"""M jobs = the understanding job (mkchain_und.make) + --inner --listen, with the repeating drill data_und_words added to practice, lr 2e-4 (the memory itself learns at 5x = 1e-3).
python evalout/mk_m2.py name init out minutes seed [--write]"""
import json, os, sys
sys.path.insert(0, ".")
import mkchain_und as U
from mkchain_night import setv, check, R

name, init, out, minutes, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
a = U.make(name, init, out, minutes, seed)
setv(a, "--recipe", "rq_ctc_lr2.py"); setv(a, "--data2", U.PRACTICE + ",data_und_words.pt")
a += [x for x in ("--inner", "--listen") if x not in a]
from mkchain_night import drop; drop(a, "--seed")      # the agent takes at most 80 arguments; seed 0 (the default) will do
check(name, a); print(len(a), "args |", " ".join(a))
if "--write" in sys.argv:
    json.dump(dict(action="stream", args=a), open(os.path.join(R, name + ".json"), "w")); print("queued", name)
