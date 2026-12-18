"""Chat set v14 = v13 (300 exchanges) grown to ~650: the same kinds with more items, plus a few new ones.  Short plain replies, one wording each.
Grow-the-world step: the closed world now works (exact replies ~50%), so widen it a step at a time."""
import random
from chat_synth2 import NUM
import chat_synth10 as W, chat_synth13

N = lambda k: NUM[k].replace("-", " ")


def pairs():
    P = list(chat_synth13.pairs()); seen = {q for q, _ in P}
    add = lambda q, a: (q not in seen) and (seen.add(q) or P.append((q, a)))
    for n in W.NAMES[20:]: add(f"My name is {n}.", f"nice to meet you {n.lower()}")
    for x in W.LIKES[15:]: add(f"I like {x}.", "that sounds nice"); add(f"Do you like {x}?", "yes i do")
    for a_, (snd, legs, col) in W.ANIMALS.items(): add(f"How many legs does a {a_} have?" if a_[0] not in "aeiou" else f"How many legs does an {a_} have?", legs if legs != "no" else "none")
    for o, p in list(W.OPP.items())[20:]: add(f"What is the opposite of {o}?", p)
    for o, p in W.OPP.items(): add(f"What is the opposite of {p}?", o)
    for i, d in enumerate(W.DAYS): add(f"What day comes before {d}?", W.DAYS[(i - 1) % 7].lower())
    for i, m in enumerate(W.MONTHS): add(f"What month comes after {m}?", W.MONTHS[(i + 1) % 12].lower())
    for a_ in range(1, 11): add(f"What comes before {N(a_)}?", N(a_ - 1))
    for a_ in range(11, 20): add(f"What comes after {N(a_)}?", N(a_ + 1))
    for a_ in range(11, 21): add(f"Is {N(a_)} odd or even?", "even" if a_ % 2 == 0 else "odd")
    for a_ in range(2, 11):
        for b in range(1, min(a_, 5) + 1): add(f"What is {N(a_)} minus {N(b)}?", N(a_ - b))
    for a_ in range(6, 11):
        for b in range(0, 6): add(f"What is {N(a_)} plus {N(b)}?", N(a_ + b))
    r = random.Random(4)
    for _ in range(40):
        a_, b = r.sample(range(0, 21), 2); add(f"Which is bigger, {N(a_)} or {N(b)}?", N(max(a_, b)))
    for _ in range(30):
        a_, b = r.sample(range(0, 21), 2); add(f"Which is smaller, {N(a_)} or {N(b)}?", N(min(a_, b)))
    for k, ws in W.KINDS.items():
        for w in ws[:6]:
            art = "" if k in ("month", "season", "color") else ("an " if w[0] in "aeiouAEIOU" else "a ")
            add(f"Is {art}{w.lower() if k != 'month' else w} {'an animal' if k == 'animal' else 'a ' + k}?", "yes")
    for w in "hand foot apple bread train house lamp milk salt ring".split(): add(f"Spell {w}.", " ".join(w)); add(f"How many letters are in {w}?", N(len(w)))
    for w in ["blue", "green", "seven", "tree", "goodbye", "friend", "happy", "sun", "rain", "music box"]: add(f"Say {w}.", w)
    return P


def synth_pairs(seed=0, max_reply=140): return pairs()


if __name__ == "__main__":
    p = pairs(); print(len(p), "exchanges,", len({a for _, a in p}), "distinct replies"); print(p[300:306])
