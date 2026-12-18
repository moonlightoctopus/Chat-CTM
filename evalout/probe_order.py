"""Two facts told: is the FIRST one harder to get back than the second?  Same pairs, asked both ways, through the chat.  python evalout/probe_order.py model.pt"""
import sys, random
sys.path.insert(0, ".")
import torch, chat_fast as C
g = random.Random(12); COL = "red blue green yellow black white pink brown".split(); TH = "ball cup hat box bag book car bed chair door key shoe kite drum lamp sock".split()
P = []
for i in range(30):
    x, y = g.sample(TH, 2); c, d = g.sample(COL, 2); P.append((x, c, y, d))
torch.manual_seed(0); chat = C.Chat(sys.argv[1], None, False)
for which in ("first", "second"):
    ok = other = 0
    for i, (x, c, y, d) in enumerate(P):
        t, want, wrong = (x, c, d) if which == "first" else (y, d, c)
        torch.manual_seed(700 + i); chat.r = C.Runner(chat.m, chat.sil, chat.r.S)
        chat.ask(f"The {x} is {c}."); chat.ask(f"The {y} is {d}."); out, _ = chat.ask(f"What color is the {t}?")
        ok += out == f"the {t} is {want}"; other += out.split()[-1:] == [wrong]
    print(f"   asked about the {which:6} fact: right {ok}/30 | gave the OTHER fact's colour {other}", flush=True)
chat.close()
