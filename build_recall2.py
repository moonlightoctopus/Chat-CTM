"""WHAT DID I JUST SAY?  (2026-12-24, from reading the model's replies: 'what did i just say' -> 'that sounds nice' / 'hist').  Two-turn conversations like build_recall.py, but the
second turn asks for the sentence itself back:  'the ball is red.' -> okay ... 'what did i just say?' -> 'you said the ball is red'.  The old memory practice (4000 conversations) is
kept in the same files, so ONE --recall file covers both; the held-out TEST has new word combinations in both kinds.
python build_recall2.py [processes] [--count]  ->  data_recall_mix2.pt (practice), data_recall_mix2_test.pt (test)"""
import random, sys
import build_recall as r
import build_und as u
import build_und2 as u2


def which_pairs(n, test, seed, banned):
    """two things, two colours told in ONE turn ('i have a red car and a blue bike.'), asked in the NEXT: 'which one is blue?' -> 'the bike'"""
    g = random.Random(seed); out = []; seen = set()
    while len(out) < n:
        x, y = g.sample(r.THINGS, 2); c, d = g.sample(r.COLOURS, 2)
        if set((x + " " + y + " " + c + " " + d).split()) & banned or r.held(x + y, c + d) != test: continue
        told = g.choice([f"i have a {c} {x} and a {d} {y}.", f"the {x} is {c} and the {y} is {d}.", f"there is a {c} {x} and a {d} {y}."])
        z, e = (x, c) if g.random() < 0.5 else (y, d); k = g.random()
        if k < 0.5: asked, ans = g.choice([f"which one is {e}?", f"which is {e}?"]), f"the {z}"
        elif k < 0.8: asked, ans = f"what color is the {z}?", f"the {z} is {e}"
        else: asked, ans = f"which one is not {e}?", f"the {y if z == x else x}"
        t = (told, asked, ans)
        if test and t in seen: continue
        seen.add(t); out.append(t)
    return out


def say_pairs(n, test, seed, banned):
    g = random.Random(seed); out = []; seen = set()
    while len(out) < n:
        k = g.random(); n_ = g.choice(r.NAMES); t, c = g.choice(r.THINGS), g.choice(r.COLOURS); f = g.choice(r.FOODS); an = g.choice(r.ANIMALS)
        told, key = g.choice([(f"my name is {n_}.", (n_, "name")), (f"my {t} is {c}.", (t, c)), (f"i like {f}.", (f, "like")), (f"i have a {an}.", (an, "have")), (f"the {t} is {c}.", (t, c)), (f"{n_} has a {an}.", (n_, an))])
        if set(" ".join(key).split()) & banned: continue
        if r.held(*key) != test and key[1] not in ("name", "like", "have"): continue
        ask = g.choice(["what did i just say?", "what did i say?", "what did i just tell you?", "say that again.", "what was that?"])
        x = (told, ask, "you said " + told.rstrip("."))
        if test and x in seen: continue
        seen.add(x); out.append(x)
    return out


if __name__ == "__main__":
    _, far = u2.vocab(); banned = set(far)
    train = r.pairs(4000, False, 11, banned) + say_pairs(2000, False, 12, banned) + which_pairs(2500, False, 13, banned); test = r.pairs(150, True, 97, banned) + say_pairs(100, True, 98, banned) + which_pairs(120, True, 99, banned)
    random.Random(3).shuffle(train)
    flat = lambda ps: [it for told, asked, answer in ps for it in ((told, "okay"), (asked, answer))]
    print(f"{len(train)} practice conversations, {len(test)} test conversations", flush=True)
    for told, asked, answer in test[-5:]: print(f"    '{told}' ... '{asked}' -> {answer}")
    if "--count" not in sys.argv:
        import torch
        st = torch.load("data_p17r.pt")["stats"]; n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
        u.render(flat(test), "recall_mix2_test", n, st)
        u.render(flat(train), "recall_mix2", n, st)
        print("RECALL2 DONE", flush=True)
