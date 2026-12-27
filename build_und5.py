"""WHICH ONE?  (2026-12-24, from reading the model's replies): 'i have a red car and a blue bike. which one is blue?' got garbage - the question form 'which one is <colour>'
was never practised, and two attributes in one breath only came as 'the cat is black and the dog is white. what colour is the dog?'.  Here two things with two colours are told in
several wordings and asked in several ways (what colour is X / which one is C / what is C / which is C / is the X C? yes-no), and 'which thing has no colour told' stays out.
Half the slots are school words, half real words from the wide list.  TEST sets: familiar things (und_bind) and words never practised (und_bindnew).
python build_und5.py [processes] [--count]  ->  data_und5.pt (practice), data_und_bind.pt, data_und_bindnew.pt (tests)"""
import random, sys
import build_und as u
import build_und2 as u2
import build_und3 as u3


def make(g, pick_thing, colours, n):
    out = []
    for _ in range(n):
        x, y = pick_thing(), pick_thing()
        while y == x: y = pick_thing()
        c, d = g.sample(colours, 2)
        told = g.choice([f"i have a {c} {x} and a {d} {y}.", f"the {x} is {c} and the {y} is {d}.", f"there is a {c} {x} and a {d} {y}.", f"my {x} is {c} and my {y} is {d}."])
        mine = told.startswith("my ")
        k = g.random(); z, e = (x, c) if g.random() < 0.5 else (y, d)
        if k < 0.35: q, a = (f"what color is the {z}?" if not mine else f"what color is my {z}?"), (f"the {z} is {e}" if not mine else f"your {z} is {e}")
        elif k < 0.65: q, a = g.choice([f"which one is {e}?", f"which is {e}?", f"what is {e}?"]), f"the {z}"
        elif k < 0.85: q, a = f"which one is not {e}?", f"the {y if z == x else x}"
        else:
            q = f"is the {z} {e}?" if g.random() < 0.5 else f"is the {z} {c if z != x else d}?"
            a = "yes" if q.endswith(f"{e}?") else "no"
            if z == x and q.endswith(f"{d}?") and e == c: a = "no"
            if z == y and q.endswith(f"{c}?") and e == d: a = "no"
        out.append((f"{told} {q}", a))
    return out


def sentences():
    practice, far = u2.vocab()
    _, out_words, new_words = u.say_words()
    banned = set(far) | set(out_words) | set(new_words) | set(u.NEW_WORDS) | {"say", "what", "who", "color", "has", "have", "does", "the", "and", "not", "yes", "no", "name", "like", "you", "your", "is", "my", "which", "one", "there", "i", "a", "an"}
    g = random.Random(20261224)
    real = sorted(x for x in u3.more_real() if x not in banned)
    school = list(u.THINGS)
    pick = lambda: g.choice(real) if g.random() < 0.5 else g.choice(school)
    train = make(g, pick, list(u.COLORS), 9000); g.shuffle(train)
    h = random.Random(5)
    tests = dict(und_bind=make(h, lambda: h.choice(school), list(u.COLORS), 160), und_bindnew=make(h, lambda: h.choice(list(u.NEW_WORDS)), list(u.COLORS), 160))
    heard = {x for q, _ in train for x in q.replace(".", " ").replace("?", " ").split()}
    leak = heard & (set(u.NEW_WORDS) | set(far)); assert not leak, f"a test word is in the practice: {sorted(leak)[:10]}"
    return train, tests, len(real)


if __name__ == "__main__":
    train, tests, nr = sentences()
    print(f"{len(train)} practice sentences | {nr} real words | tests", {k: len(v) for k, v in tests.items()}, flush=True)
    for q, a in random.Random(2).sample(train, 10): print("   ", q, "->", a)
    if "--count" not in sys.argv:
        import torch
        st = torch.load("data_p17r.pt")["stats"]; n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
        for name, pairs in tests.items(): u.render(pairs, name, n, st)
        u.render(train, "und5", n, st)
        print("UND5 DONE", flush=True)
