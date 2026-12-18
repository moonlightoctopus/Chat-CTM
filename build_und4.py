"""ONE FACT AND ITS QUESTION IN ONE BREATH (2026-12-13, from the user's own tests): 'the ball is red. what color is the ball?' was never practised (practice always had TWO things
joined by 'and'), and new things could not be spelled.  Half the slots are the familiar school words, half REAL words from the wide list (spelling real English).
python build_und4.py [processes] [--count]  ->  data_und4.pt (practice), data_und_one.pt (test, familiar things), data_und_onenew.pt (test, never-practised things)"""
import random, sys
import build_und as u
import build_und2 as u2
import build_und3 as u3
import build_words as w


def sentences():
    practice, far = u2.vocab()
    _, out_words, new_words = u.say_words()
    banned = set(far) | set(out_words) | set(new_words) | set(u.NEW_WORDS) | {"say", "what", "who", "color", "has", "have", "does", "the", "and", "not", "yes", "name", "like", "you", "your", "is", "my", "do", "i"}
    g = random.Random(20261213)
    real = sorted(x for x in u3.more_real() if x not in banned)
    school = dict(thing=u.THINGS, colour=u.COLORS, name=u.NAMES, animal=u.ANIMALS, food=u.FOODS)
    pick = lambda kind, p_new: g.choice(real) if g.random() < p_new else g.choice(school[kind])

    def thing(p_new):
        x = pick("thing", p_new)
        return f"{g.choice(real)} {x}" if g.random() < 0.12 else x                    # some things have two words

    def colour_q(x, c):
        k = g.random()
        if k < 0.75: return (f"the {x} is {c}. what color is the {x}?", f"the {x} is {c}")
        return (f"my {x} is {c}. what color is my {x}?", f"your {x} is {c}")

    train = []
    for _ in range(7000): train.append(colour_q(thing(0.5), pick("colour", 0.15)))
    for _ in range(1200):
        a = pick("animal", 0.5); train.append((f"i have a {a}. what do i have?", f"you have a {a}"))
    for _ in range(900):
        f = pick("food", 0.5); train.append((f"i like {f}. what do i like?", f"you like {f}"))
    for _ in range(900):
        n = pick("name", 0.3); a = pick("animal", 0.3); train.append((f"{n} has a {a}. who has the {a}?", n))
    for _ in range(600):
        n = pick("name", 0.5); train.append((f"my name is {n}. what is my name?", f"your name is {n}"))
    g.shuffle(train)

    def test_set(things, seed, n=160):
        h = random.Random(seed); out = []
        for i in range(n):
            x = things[i % len(things)]; c = h.choice(u.COLORS)
            out.append((f"the {x} is {c}. what color is the {x}?", f"the {x} is {c}"))
        return out

    tests = dict(und_one=test_set(list(u.THINGS), 1), und_onenew=test_set(list(u.NEW_WORDS), 2))
    heard = {x for q, _ in train for x in q.replace(".", " ").replace("?", " ").split()}
    assert not heard & (set(u.NEW_WORDS) | set(far)), "a test word is in the practice"
    return train, tests, len(real)


if __name__ == "__main__":
    train, tests, nr = sentences()
    print(f"{len(train)} practice sentences | {nr} real words | tests", {k: len(v) for k, v in tests.items()}, flush=True)
    for q, a in random.Random(2).sample(train, 6): print("   ", q, "->", a)
    if "--count" not in sys.argv:
        import torch
        st = torch.load("data_p17r.pt")["stats"]; n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
        for name, pairs in tests.items(): u.render(pairs, name, n, st)
        u.render(train, "und4", n, st)
        print("UND4 DONE", flush=True)
