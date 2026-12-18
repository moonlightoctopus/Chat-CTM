"""LESION / REACTIVATION test (like switching memory traces off in an animal): two facts, then a question; the recall memory is allowed to see
both facts / only the right one / only the other one / neither.  Shows whether 'asks the first, gets the other's colour' is the CHOICE of memory or something later."""
import sys, random, copy, collections
sys.path.insert(0, ".")
import torch, chat_fast as C
g = random.Random(12); COL = "red blue green yellow black white pink brown".split(); TH = "ball cup hat box bag book car bed chair door key shoe kite drum lamp sock".split()
torch.manual_seed(0); chat = C.Chat(sys.argv[1], None, False)
HIDE = set(); SEEN = [None]; orig = chat.m.listen._recall_step
def step(v, clock, sound, spoke, cur, h1, st, kw=None, vw=None):
    real = st["rt"]; st2 = st
    if HIDE:
        shown = real.clone(); shown[torch.isin(real, torch.tensor(sorted(HIDE)))] = -2; st2 = dict(st, rt=shown)
    out, kept = orig(v, clock, sound, spoke, cur, h1, st2, kw, vw)
    if HIDE: kept["rt"] = torch.where(torch.isin(real, torch.tensor(sorted(HIDE))), real, kept["rt"])
    SEEN[0] = kept["rt"]; return out, kept
chat.m.listen._recall_step = step
turns = lambda: {int(t) for t in SEEN[0][0].tolist() if t >= 0}
def keep():
    r = chat.r; return copy.deepcopy((r.state, r.logits, r.fb_c, r.fb_left, r.prev, r.quiet, r.moments))
def back(s):
    r = chat.r; r.state, r.logits, r.fb_c, r.fb_left, r.prev, r.quiet, r.moments = copy.deepcopy(s)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 24
res = collections.Counter(); told_ok = 0
def table(done):
  print(f"{sys.argv[1]}: {done} pairs (both facts stored in separate turns: {told_ok})", flush=True)
  for which in ("first", "second"):
    for cond in ("sees both", "sees only the right fact", "sees only the other fact", "sees neither"):
        print(f"  asked about the {which:6s} | {cond:26s} | right {res[(which, cond, 'right')]:2d} | other's colour {res[(which, cond, chr(111)+'ther' + chr(39) + 's colour')]:2d} | else {res[(which, cond, 'else')]:2d}")
for i in range(N):
    (x, y), (c, d) = g.sample(TH, 2), g.sample(COL, 2)
    chat.r = C.Runner(chat.m, chat.sil, chat.r.S); torch.manual_seed(100 + i)
    chat.ask(f"The {x} is {c}."); t1 = turns(); chat.ask(f"The {y} is {d}."); t2 = turns() - t1; told_ok += bool(t1) and bool(t2); snap = keep()
    for which, thing, mine, theirs, own, oth in (("first", x, c, d, t1, t2), ("second", y, d, c, t2, t1)):
        for cond, hide in (("sees both", set()), ("sees only the right fact", oth), ("sees only the other fact", own), ("sees neither", own | oth)):
            back(snap); HIDE.clear(); HIDE.update(hide); torch.manual_seed(7000 + i)
            out, _ = chat.ask(f"What color is the {thing}?"); HIDE.clear()
            words = out.split(); res[(which, cond, "right" if out == f"the {thing} is {mine}" else "other's colour" if words and words[-1] == theirs else "else")] += 1
    if i % 4 == 3 or i == N - 1: table(i + 1)
chat.close()
