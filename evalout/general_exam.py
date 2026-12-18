"""GENERAL-SKILLS EXAM, modelled on the user's own test of nUv1 (2026-12-16 ~23:00), typed through chat_fast like theirs; one fresh brain per item.
The things asked about are words build_gen.py never practises.  'exact' = the whole reply; 'gist' = the word that answers it is there (spelling of new words aside).
python evalout/general_exam.py model.pt [...]"""
import sys, random
sys.path.insert(0, ".")
import torch, chat_fast as C

N = 16
g = random.Random(17)
NEW = "trumpet guitar castle owl zebra mango canoe scooter comic necklace sandwich lemonade garden rocket basket mirror".split()
COL = "red blue green yellow black white pink brown".split(); NUM = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twentyone twentytwo twentythree twentyfour twentyfive".split()
DOING = [("wearing", "necklace"), ("wearing", "glasses"), ("eating", "mango"), ("eating", "sandwich"), ("drinking", "lemonade"), ("reading", "comic"), ("holding", "owl"), ("holding", "trumpet"),
         ("carrying", "basket"), ("riding", "scooter"), ("riding", "canoe"), ("playing", "guitar"), ("playing", "trumpet"), ("building", "castle"), ("watching", "zebra"), ("drawing", "owl")]
a_ = lambda n: n if n == "glasses" else ("an " if n[0] in "aeiou" else "a ") + n


def exam():
    E = {k: [] for k in ("colour of a new word", "what am I doing", "plural", "yes or no", "times", "small talk")}
    for i in range(N):
        x, c = NEW[i], g.choice(COL); E["colour of a new word"].append(([f"The {x} is {c}. What color is the {x}?"] if i % 2 else [f"The {x} is {c}.", f"What color is the {x}?"], f"the {x} is {c}", c))
        v, x = DOING[i]; E["what am I doing"].append(([f"I am {v} {a_(x)}.", f"What am I {v}?"], f"you are {v} {a_(x)}", x))
        x, c = ["shoes", "trumpets", "guitars", "owls", "castles", "comics", "mangos", "zebras"][i % 8], g.choice(COL)
        E["plural"].append(([f"My {x} are {c}.", f"What color are my {x}?"], f"your {x} are {c}", f"are {c}"))
        x, c, c2 = NEW[(i + 5) % len(NEW)], g.choice(COL), g.choice(COL); c2 = c if i % 2 else (c2 if c2 != c else COL[(COL.index(c) + 1) % 8]); w = "yes" if c2 == c else "no"
        E["yes or no"].append(([f"The {x} is {c}.", f"Is the {x} {c2}?"], w, w))
        a, b = g.randrange(1, 6), g.randrange(1, 6)
        if i % 2: E["times"].append(([f"What is {NUM[a]} times {NUM[b]}?"], NUM[a * b], NUM[a * b]))
        else:
            yes = i % 4 == 0; p = a * b if yes else a * b + g.choice([1, 2]); E["times"].append(([f"Is {NUM[a]} times {NUM[b]} {NUM[p]}?"], "yes" if yes else "no", "yes" if yes else "no"))
    good = "i am doing well thank you"
    talk = [("How's your day going?", good), ("How was your day?", good), ("How are you doing today?", good), ("How's it going?", good), ("My day is going well.", "that is good to hear"),
            ("I had a good day.", "that is good to hear"), ("I had a bad day.", "i am sorry to hear that"), ("My day was awful.", "i am sorry to hear that")]
    E["small talk"] = [([q], w, w.split()[-1]) for q, w in talk]
    return E


USER = ["Hello!", "How's your day going?", "My day is going well.", "The triangular prism is red. What color is the triangular prism?", "I am wearing a T-shirt. What am I wearing?",
        "What is one plus one?", "What is 2*2?", "Is two times two four?", "What? Two times two IS four!", "My shoes are red. What color are my shoes?"]

if __name__ == "__main__":
    E = exam()
    for path in sys.argv[1:]:
        torch.manual_seed(0); chat = C.Chat(path, None, False); tot = gst = n_all = 0
        for skill, items in E.items():
            ok = gist = 0; wrong = ""
            for i, (turns, want, key) in enumerate(items):
                torch.manual_seed(500 + i); chat.r = C.Runner(chat.m, chat.sil, chat.r.S)
                for t in turns: out, _ = chat.ask(t)
                e = out == want; k = f" {key} " in f" {out} " or e
                ok += e; gist += k
                if not e and not wrong: wrong = f"wanted '{want}', said '{out}'"
            print(f"   {skill:22} exact {ok:2d}/{len(items)}  gist {gist:2d}   {wrong[:100]}", flush=True); tot += ok; gst += gist; n_all += len(items)
        print(f"GEN {path}: exact {tot}/{n_all} | gist {gst}/{n_all}", flush=True)
        torch.manual_seed(0); chat.r = C.Runner(chat.m, chat.sil, chat.r.S)
        for t in USER: print(f"      you> {t}\n      ctm> {chat.ask(t)[0]}", flush=True)
        chat.close()
