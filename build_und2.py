"""UNDERSTANDING school, wide vocabulary (2026-12-07).  nM3 answered about what it was just told, but only with the few words of the first school (8 colours, 16 things,
12 names): "the tree is purple" came out as nonsense.  Here every slot is filled from thousands of different words (half real, half made up, plus the first school's),
so the only way to answer is to take the word from what was just heard.  Yes/no is half yes, half no (the first school's was 87% "no"), with traps where the asked colour
is mentioned about the OTHER thing.  TEST sets use 300 words that occur in no practice sentence.
python build_und2.py [processes] [--count]  ->  data_und2.pt (practice), data_und_far{col,who,yn,me}.pt (tests)"""
import random, re, sys
import build_und as u
import build_words as w

PEOPLE = ("peter paul mary john lucy kate adam ruth owen nora ivan olga hugo ella liam ava mason chloe henry grace ethan maya isaac ruby oscar luna felix iris "
          "arthur clara elliot hazel jasper wren silas june milo pearl rory stella theo vera wyatt zara amir bea carl dina eric fay gus hana ian jill kurt lena").split()
HUES = "purple orange gray gold silver violet tan navy lime coral teal beige ivory ruby olive".split()
BEASTS = "tiger zebra mouse goat snake whale otter badger beaver rabbit monkey parrot turtle donkey camel eagle shark moose panda koala".split()


def vocab():
    g = random.Random(2024)
    _, out_words, new_words = u.say_words(); banned = set(out_words) | set(new_words) | set(u.NEW_WORDS) | {"say", "what", "who", "color", "has", "have", "does", "the", "and", "not", "yes", "name", "like", "you", "your"}
    real = [x for x in w.library_words() if x not in banned]
    fake = w.made_up(g, 2000, banned | set(real))
    pool = real + fake + [x for x in HUES + BEASTS + PEOPLE if x not in banned]
    pool = sorted(set(pool)); g.shuffle(pool)
    school = set(u.THINGS + u.COLORS + u.NAMES + u.ANIMALS + u.FOODS + HUES + BEASTS + PEOPLE)
    far = [x for x in pool if x not in school][:300]                       # words that are only ever TESTED
    return [x for x in pool if x not in set(far)], far


class Maker:
    def __init__(self, g, words, test):
        self.g, self.words, self.test = g, words, test
        self.first = dict(thing=u.THINGS, colour=u.COLORS + HUES, name=u.NAMES + PEOPLE, animal=u.ANIMALS + BEASTS, food=u.FOODS)

    def word(self, kind, used):
        while True:
            if self.test or self.g.random() < 0.6: x = self.g.choice(self.words)
            else: x = self.g.choice(self.first[kind])
            if x not in used: used.add(x); return x

    def ok(self, *pairs):
        """never practise the held-out pairs of the first school (its tests stay fair)"""
        for al, bl, a, b in pairs:
            if a in al and b in bl and u.held(al, bl, a, b): return False
        return True

    def two(self, k1, k2):
        while True:
            used = set(); a, c1, b, c2 = self.word(k1, used), self.word(k2, used), self.word(k1, used), self.word(k2, used)
            al, bl = (u.THINGS, u.COLORS) if k1 == "thing" else (u.NAMES, u.ANIMALS)
            if self.ok((al, bl, a, c1), (al, bl, b, c2)): return a, c1, b, c2

    def col(self):
        a, c1, b, c2 = self.two("thing", "colour"); i = self.g.randrange(2); t, c = (a, c1) if i == 0 else (b, c2)
        s = f"the {a} is {c1} and the {b} is {c2}."
        return (f"{s} what color is the {t}?", f"the {t} is {c}") if self.g.random() < 0.6 else (f"{s} what is {c}?", f"the {t}")

    def who(self):
        n1, a1, n2, a2 = self.two("name", "animal"); i = self.g.randrange(2); n, a = (n1, a1) if i == 0 else (n2, a2)
        s = f"{n1} has a {a1} and {n2} has a {a2}."
        return (f"{s} who has the {a}?", n) if self.g.random() < 0.55 else (f"{s} what does {n} have?", f"a {a}")

    def yn(self):
        yes = self.g.random() < 0.5; things = self.g.random() < 0.6; twice = self.g.random() < 0.6
        a, c1, b, c2 = self.two("thing", "colour") if things else self.two("name", "animal")
        i = self.g.randrange(2) if twice else 0; x, own, other = (a, c1, c2) if i == 0 else (b, c2, c1)
        if yes: q = own
        elif twice and self.g.random() < 0.7: q = other                     # the trap: that word WAS said, about the other one
        else: q = self.word("colour" if things else "animal", {c1, c2, a, b})
        if things: s = f"the {a} is {c1} and the {b} is {c2}." if twice else f"the {a} is {c1}."; ask = f"is the {x} {q}?"
        else: s = f"{a} has a {c1} and {b} has a {c2}." if twice else f"{a} has a {c1}."; ask = f"does {x} have a {q}?"
        return f"{s} {ask}", "yes" if yes else "no"

    def me(self):
        r = self.g.random(); used = set()
        if r < 0.35: n = self.word("name", used); return f"my name is {n}. what is my name?", f"your name is {n}"
        if r < 0.7:
            while True:
                used = set(); t, c = self.word("thing", used), self.word("colour", used)
                if self.ok((u.THINGS, u.COLORS, t, c)): return f"my {t} is {c}. what color is my {t}?", f"your {t} is {c}"
        if r < 0.85: f = self.word("food", used); return f"i like {f}. what do i like?", f"you like {f}"
        a = self.word("animal", used); return f"i have a {a}. what do i have?", f"you have a {a}"


def sentences():
    practice, far = vocab(); g = random.Random(20261207); m = Maker(g, practice, False); train = []
    for fn, n in ((m.col, 5000), (m.who, 5000), (m.yn, 4500), (m.me, 2500)):
        seen = set()
        while len(seen) < n:
            q, a = fn()
            if q not in seen: seen.add(q); train.append((q, a))
    tm = Maker(random.Random(555), far, True); tests = {}
    for name, fn, n in (("farcol", tm.col, 150), ("farwho", tm.who, 150), ("faryn", tm.yn, 160), ("farme", tm.me, 100)):
        out = []
        while len(out) < n: out.append(fn())
        tests[name] = out
    heard = {x for q, _ in train for x in re.findall(r"[a-z]+", q)}
    assert not heard & set(far), "a test-only word is in the practice"
    return train, tests


if __name__ == "__main__":
    train, tests = sentences()
    yn = [a for _, a in train if a in ("yes", "no")]
    print("train", len(train), "| tests", {k: len(v) for k, v in tests.items()}, "| yes share of yes/no:", round(yn.count("yes") / len(yn), 3))
    for q, a in random.Random(3).sample(train, 10) + [tests[k][0] for k in tests]: print("   ", q, "->", a)
    if "--count" not in sys.argv:
        import torch
        st = torch.load("data_p17r.pt")["stats"]; n = int(sys.argv[1]) if len(sys.argv) > 1 else 11
        for k, v in tests.items(): u.render(v, "und_" + k, n, st)
        u.render(train, "und2", n, st)
        print("UND2 DONE", flush=True)
