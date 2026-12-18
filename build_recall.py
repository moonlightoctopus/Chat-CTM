"""MEMORY school (2026-12-11, BRAIN.md: the hippocampus keeps something heard once).  Two-turn conversations: it is TOLD something, answers "okay", and later is ASKED about it.
Items come in pairs [told, asked, told, asked, ...]; stream.py --recall puts them one after the other in the same stream.
Test pairs use word combinations that are never practised.   python build_recall.py [processes] [--count]  ->  data_recall.pt, data_recall_test.pt"""
import random, sys
import build_und as u
import build_und2 as u2

THINGS, COLOURS = u.THINGS, u.COLORS + u2.HUES
NAMES, ANIMALS, FOODS = u.NAMES + u2.PEOPLE, u.ANIMALS + u2.BEASTS, u.FOODS


def held(a, b):                                                                  # one combination in eight is kept for the test
    return sum(map(ord, a + "+" + b)) % 8 == 0


def pair(g, test, banned):
    while True:
        k = g.random()
        if k < 0.2:
            n, extra = g.choice(NAMES), g.choice(ANIMALS); x = (f"my name is {n}.", "what is my name?", f"your name is {n}"); a, b = n, "name"
        elif k < 0.4:
            t, c = g.choice(THINGS), g.choice(COLOURS); x = (f"my {t} is {c}.", f"what color is my {t}?", f"your {t} is {c}"); a, b = t, c
        elif k < 0.55:
            f = g.choice(FOODS); n = g.choice(NAMES); x = (f"i like {f}.", "what do i like?", f"you like {f}"); a, b = f, "like"
        elif k < 0.65:
            an = g.choice(ANIMALS); x = (f"i have a {an}.", "what do i have?", f"you have a {an}"); a, b = an, "have"
        elif k < 0.83:
            t, c = g.choice(THINGS), g.choice(COLOURS); x = (f"the {t} is {c}.", f"what color is the {t}?", f"the {t} is {c}"); a, b = t, c
        else:
            n, an = g.choice(NAMES), g.choice(ANIMALS); x = (f"{n} has a {an}.", f"who has the {an}?", n); a, b = n, an
        if set((a + " " + b).split()) & banned: continue
        single = b in ("name", "like", "have")                                    # one-word facts: nothing to hold out
        if single or held(a, b) == test: return x


def pairs(n, test, seed, banned):
    g = random.Random(seed); out = []; seen = set()
    while len(out) < n:
        x = pair(g, test, banned)
        if test and x in seen: continue
        seen.add(x); out.append(x)
    return out


if __name__ == "__main__":
    _, far = u2.vocab(); banned = set(far)
    train, test = pairs(4000, False, 11, banned), pairs(150, True, 97, banned)
    flat = lambda ps: [it for told, asked, answer in ps for it in ((told, "okay"), (asked, answer))]
    print(f"{len(train)} practice conversations, {len(test)} test conversations", flush=True)
    for told, asked, answer in test[:5]: print(f"    '{told}' ... '{asked}' -> {answer}")
    if "--count" not in sys.argv:
        import torch
        st = torch.load("data_p17r.pt")["stats"]; n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
        u.render(flat(test), "recall_test", n, st)
        u.render(flat(train), "recall", n, st)
        print("RECALL DONE", flush=True)
