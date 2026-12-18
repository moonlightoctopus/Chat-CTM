"""EXAM THROUGH THE USER'S OWN PATH: questions typed as the user types them (capitals, full stops), through chat_fast, one fresh brain per item.
The training tests use other recordings and missed a chat fault for days (2026-12-14); this one cannot.  python evalout/chat_exam.py model.pt [...]"""
import sys, random
sys.path.insert(0, ".")
import torch, chat_fast as C

g = random.Random(11); COL = "red blue green yellow black white pink brown".split(); TH = "ball cup hat box bag book car bed chair door key shoe kite drum lamp sock".split()
NM = "June Sam Kim Tom Anna Ben Lucy Max Leo Emma".split(); AN = "dog cat frog pig cow horse duck fox".split(); NUM = "zero one two three four five six seven eight nine ten".split()
def cap(s): return s[0].upper() + s[1:]

def exam(n=20):
    E = {k: [] for k in ("fact and question in one line", "fact, then question", "two facts, then ask", "a changed fact", "my name", "who has what", "say a common word", "add two numbers")}
    for i in range(n):
        x, y = g.sample(TH, 2); c, d = g.sample(COL, 2); nm, nm2 = g.sample(NM, 2); a, b = g.sample(AN, 2)
        E["fact and question in one line"].append(([f"The {x} is {c}. What color is the {x}?"], f"the {x} is {c}"))
        E["fact, then question"].append(([f"The {x} is {c}.", f"What color is the {x}?"], f"the {x} is {c}"))
        E["two facts, then ask"].append(([f"The {x} is {c}.", f"The {y} is {d}.", f"What color is the {x}?"], f"the {x} is {c}"))
        E["a changed fact"].append(([f"My {x} is {c}.", f"My {x} is {d}.", f"What color is my {x}?"], f"your {x} is {d}"))
        E["my name"].append(([f"My name is {nm}.", "What is my name?"], f"your name is {nm.lower()}"))
        E["who has what"].append(([f"{nm} has a {a} and {nm2} has a {b}. What does {nm2} have?"], f"a {b}"))
        w = g.choice("apple table water house window garden music yellow mother friend school animal flower river orange".split())
        E["say a common word"].append(([f"Say {w}."], w))
        p, q = g.randint(1, 5), g.randint(1, 5); E["add two numbers"].append(([f"What is {NUM[p]} plus {NUM[q]}?"], NUM[p + q]))
    return E

E = exam()
for path in sys.argv[1:]:
    torch.manual_seed(0); chat = C.Chat(path, None, False); tot = 0; n_all = 0; rows = []
    for skill, items in E.items():
        ok = 0; wrong = ""
        for i, (turns, want) in enumerate(items):
            torch.manual_seed(500 + i); chat.r = C.Runner(chat.m, chat.sil, chat.r.S)
            for t in turns: out, _ = chat.ask(t)
            got = out.split()[-1:] == want.split() if skill == "add two numbers" else out == want
            ok += got
            if not got and not wrong: wrong = f"wanted '{want}', said '{out}'"
        rows.append(f"   {skill:32} {ok:2d}/{len(items)}   {wrong[:110]}"); tot += ok; n_all += len(items)
        print(rows[-1], flush=True)
    print(f"{path}: {tot}/{n_all}", flush=True); chat.close()
