"""Does it still remember after you take time to type?  Tell it a fact, let the brain idle (as --alwayson does), then ask.
Practice only ever had 0.2-0.9 s of quiet between turns.  python evalout/probe_gap.py model.pt [model2.pt ...]"""
import sys, random
sys.path.insert(0, ".")
import torch, chat_fast as C

g = random.Random(3); CASES = []
for x in "ball cup hat box bag book car bed".split():
    c = g.choice("red blue green yellow black white pink brown".split()); CASES.append((f"The {x} is {c}.", f"What color is the {x}?", f"the {x} is {c}"))
for n in "June Sam Kim Tom Anna Ben Lucy Max".split(): CASES.append((f"My name is {n}.", "What is my name?", f"your name is {n.lower()}"))
PAUSES = [0, 100, 500, 1500]                                                   # extra idle moments (20 ms each): 0 s, 2 s, 10 s, 30 s

for path in sys.argv[1:]:
    torch.manual_seed(0); chat = C.Chat(path, None, False); print(f"== {path} (of 8 colours / 8 names)", flush=True)
    for n in PAUSES:
        ok = [0, 0]; eg = []
        for i, (fact, ask, want) in enumerate(CASES):
            torch.manual_seed(100 + i); chat.r = C.Runner(chat.m, chat.sil, chat.r.S); chat.ask(fact)
            with torch.inference_mode():
                for f in chat.r.noise(n): chat.r.tick(f)
            out, _ = chat.ask(ask); ok[i // 8] += out == want
            if i in (0, 8): eg.append(out)
        print(f"   extra pause {n * 0.02:4.0f} s: colour {ok[0]}/8  name {ok[1]}/8  | e.g. {eg}", flush=True)
    chat.close()
