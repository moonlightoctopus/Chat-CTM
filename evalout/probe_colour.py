"""'The X is C. What color is the X?' in three forms, familiar and unfamiliar things, each asked in a FRESH brain.
python evalout/probe_colour.py model.pt [model2.pt ...]"""
import sys, difflib
sys.path.insert(0, ".")
import torch, chat_fast as C

FAMILIAR = [("ball", "red"), ("box", "green"), ("cup", "blue"), ("hat", "black"), ("car", "white"), ("key", "brown"), ("book", "pink"), ("door", "gray")]
NEW = [("spoon", "red"), ("ladder", "blue"), ("pillow", "green"), ("wagon", "black"), ("triangular prism", "white"), ("rectangular prism", "brown"), ("candle", "white"), ("robot", "brown")]
FORMS = {"one sentence (your way)": lambda x, c, y, d: [f"The {x} is {c}. What color is the {x}?"],
         "two things, as practised": lambda x, c, y, d: [f"The {x} is {c} and the {y} is {d}. What color is the {x}?"],
         "fact, then question": lambda x, c, y, d: [f"The {x} is {c}.", f"What color is the {x}?"]}

for path in sys.argv[1:]:
    chat = C.Chat(path, None, False); S = chat.r.S; print(f"== {path}", flush=True)
    for fname, form in FORMS.items():
        for label, things in (("familiar", FAMILIAR), ("new", NEW)):
            exact = colour = 0; seen = []
            for i, (x, c) in enumerate(things):
                y, d = FAMILIAR[(i + 3) % len(FAMILIAR)]; torch.manual_seed(100 + i); chat.r = C.Runner(chat.m, chat.sil, S)
                for line in form(x, c, y, d): out, _ = chat.ask(line)
                exact += out.strip() == f"the {x} is {c}"; colour += out.strip().split()[-1:] == [c]; seen.append(out)
            print(f"   {fname:26} {label:9} whole answer {exact}/{len(things)} | right colour {colour}/{len(things)} | {' / '.join(seen[:4] if label == 'familiar' else seen[3:7])}", flush=True)
    chat.close()
