"""Do the chat's long quiets between turns (80 moments; practice had 10-45) hurt memory?  Same two-fact and name items, only GAP/AFTER change."""
import sys, random
sys.path.insert(0, ".")
import torch, chat_fast as C
g = random.Random(12); COL = "red blue green yellow black white pink brown".split(); TH = "ball cup hat box bag book car bed chair door key shoe kite drum lamp sock".split(); NM = "June Sam Kim Tom Anna Ben Lucy Max Leo Emma".split()
two, name = [], []
for i in range(30):
    x, y = g.sample(TH, 2); c, d = g.sample(COL, 2); a = (x, c, y)[0]
    two.append(([f"The {x} is {c}.", f"The {y} is {d}.", f"What color is the {x if i % 2 else y}?"], f"the {x if i % 2 else y} is {c if i % 2 else d}"))
for i in range(20): n = NM[i % 10]; name.append(([f"My name is {n}.", "What is my name?"], f"your name is {n.lower()}"))
torch.manual_seed(0); chat = C.Chat(sys.argv[1], None, False)
for gap, after in ((60, 100), (40, 20)):
    C.GAP, C.AFTER = gap, after; res = []
    for items in (two, name):
        ok = 0
        for i, (turns, want) in enumerate(items):
            torch.manual_seed(700 + i); chat.r = C.Runner(chat.m, chat.sil, chat.r.S)
            for t in turns: out, _ = chat.ask(t)
            ok += out == want
        res.append(ok)
    print(f"   quiet before {gap}, after {after}: two facts {res[0]}/30 | name {res[1]}/20", flush=True)
chat.close()
