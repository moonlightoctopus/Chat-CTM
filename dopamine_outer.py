"""dopamine_outer.py - the OUTER loop (evolution).  python dopamine_outer.py [gens] [steps] [per_gen]
Each candidate = a pair of weights (wa, wh): how much the dopamine counts  wa = its ear+memory agreeing with what it says (grounded in its own perception)  and
wh = its own confidence (HACKABLE: can be raised without being right).  A candidate lives one 'lifetime' (dopamine_mini.py B --arm mix from A.pt) and its FITNESS is the
exact-name score on unseen names, measured OUTSIDE it.  The best candidates are mutated into the next generation.  Nothing here ever shows the learner the right letters.
Needs A.pt (phase A) in the current folder.  Results: outer_results.txt"""
import random, re, subprocess, sys, time

gens = int(sys.argv[1]) if len(sys.argv) > 1 else 2; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 300; per = int(sys.argv[3]) if len(sys.argv) > 3 else 6
rng = random.Random(21); pop = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] + [(rng.random(), rng.random()) for _ in range(per - 3)]
log = open("outer_results.txt", "a")
for g in range(gens):
    scored = []
    for i in range(0, len(pop), 3):                                                   # three lifetimes at a time (4 threads each)
        procs = []
        for j, (wa, wh) in enumerate(pop[i:i + 3]):
            name = f"g{g}c{i + j}"
            procs.append((wa, wh, name, subprocess.Popen(["python", "dopamine_mini.py", "B", "--arm", "mix", "--wa", f"{wa:.3f}", "--wh", f"{wh:.3f}", "--steps", str(steps),
                          "--lr", "3e-3", "--temp", "2.0", "--threads", "4"], stdout=open(name + ".log", "w"), stderr=subprocess.STDOUT)))
        for wa, wh, name, p in procs:
            p.wait(); txt = open(name + ".log", errors="replace").read(); m = re.search(r"RESULT mix: whole name exact ([0-9.]+) \| name letters right ([0-9.]+)", txt)
            ex, lt = (float(m.group(1)), float(m.group(2))) if m else (-1.0, -1.0); scored.append((lt + ex, ex, lt, wa, wh))
            line = f"gen {g} {name}: wa {wa:.2f} wh {wh:.2f} -> whole name exact {ex:.2f}, name letters right {lt:.2f}"; print(line, flush=True); log.write(line + "\n"); log.flush()
    scored.sort(reverse=True); best = scored[:2]; print(f"gen {g} best: wa {best[0][3]:.2f} wh {best[0][4]:.2f} (fitness {best[0][0]:.2f})", flush=True)
    pop = [(max(0.0, b[3] + rng.gauss(0, 0.25)), max(0.0, b[4] + rng.gauss(0, 0.25))) for b in best for _ in range(per // 2)]
