"""consistency.py - does it give the SAME answer every time?   python evalout/consistency.py pilot/a.pt [pilot/b.pt ...] [--seeds 5]
Each question (evalout/read_q.txt, one per line, asked on its own, fresh start) is asked with SEEDS different room-noise seeds; score = average share of the
most common reply (1.0 = always the same words).  Also prints the replies of the first questions so you can read them."""
import sys, os, collections, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import chat_fast as cf
n = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 5
qs = [l.strip() for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "read_q.txt"), encoding="utf8") if l.strip()]
for path in [a for a in sys.argv[1:] if a.endswith(".pt")]:
    sp = float(sys.argv[sys.argv.index("--spont") + 1]) if "--spont" in sys.argv else None
    c = cf.Chat(path, sp, False); shares = []
    for q in qs:
        outs = []
        for s in range(n):
            c.r = cf.Runner(c.m, c.sil, c.r.S); c.hist = []; outs.append(c.ask(q, 1000 + s)[0].strip())
        top = collections.Counter(outs).most_common(1)[0]; shares.append(top[1] / n)
        print(f"  {q!r}: {top[1]}/{n} same -> {top[0]!r}" + ("" if top[1] == n else "   others: " + " | ".join(sorted(set(outs) - {top[0]}))[:90]), flush=True)
    print(f"CONSISTENCY {path}: {sum(shares) / len(shares):.3f} over {len(qs)} questions x {n} seeds", flush=True); c.close()
