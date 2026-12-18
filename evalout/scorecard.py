"""All conversation tests for one or more models, run SIDE BY SIDE on this PC's CPU, then one table.
python evalout/scorecard.py base.pt other.pt ...        (the first model is the one the others are compared with)"""
import os, re, subprocess, sys, time

TESTS = [("one fact (900)", ["evalout/score_recall.py", "data_recall_testbig.pt"], r"^SCORE (\S+?): exact (\S+)"),
         ("two facts told (900)", ["evalout/score_multi.py"], r"^SCORE2 (\S+?): exact (\S+)"),
         ("four facts told (450)", ["evalout/score_long.py"], r"^LONG (\S+?): exact (\S+)"),
         ("changed fact: newer", ["evalout/score_update.py"], r"^UPDATE (\S+?): newer value (\S+)"),
         ("ordinary questions", ["evalout/score_chat.py"], r"^CHAT (\S+?): exact (\S+)")]

models = sys.argv[1:]; t0 = time.time()
env = dict(os.environ, CTM_THREADS="3", SCORE_THREADS="3", OMP_NUM_THREADS="3", PYTHONIOENCODING="utf-8")
names = [os.path.splitext(os.path.basename(m))[0] for m in models]
logs = [f"evalout/logs_1213/card_{'_'.join(names)}_{i}.txt" for i in range(len(TESTS))]
os.makedirs("evalout/logs_1213", exist_ok=True)
procs = [subprocess.Popen([sys.executable, "-u"] + cmd + models, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env) for (_, cmd, _), log in zip(TESTS, logs)]
for p in procs: p.wait()
print("test".ljust(24) + " ".join(n.rjust(8) for n in names))
for (label, _, pat), log in zip(TESTS, logs):
    got = {}
    for line in open(log, errors="replace"):
        m = re.match(pat, line)
        if m: got[m.group(1)] = m.group(2)
    d = [re.search(r"\| vs \S+: (\S+) \+- (\S+)", l) for l in open(log, errors="replace") if re.match(pat, l)]
    print(label.ljust(24) + " ".join(got.get(m, "-").rjust(8) for m in models) + "   " + "  ".join(f"{x.group(1)} +- {x.group(2)}" for x in d if x))
print(f"({(time.time() - t0) / 60:.1f} min)")
