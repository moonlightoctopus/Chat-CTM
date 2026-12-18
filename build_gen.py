"""GENERAL practice (2026-12-17, from the user's own test of nUv1: colours were fine; "wearing", plurals, new two-word things, "times" and small talk were not).
New relations over many words, plurals, yes/no checks of what was just said, times tables, small talk.  Some words are NEVER practised (the exam uses them).
python build_gen.py [processes] [--count]  ->  data_und_gen.pt (one breath), data_recall_gen.pt (data_recall.pt + two-turn pairs of the new kinds)
The name data_und_* keeps these replies out of the fixed answer classes, so older models load unchanged."""
import random, sys
import build_und as u

# never practised anywhere in this file (the exam's words); NEW_WORDS are the older exam's held-out words
HELD = set(u.NEW_WORDS.split() if isinstance(u.NEW_WORDS, str) else u.NEW_WORDS) | set(
    "triangular rectangular prism t-shirt tshirt shoe shoes glasses necklace trumpet guitar sandwich lemonade comic canoe scooter castle owl zebra mango".split())

NOUNS = """apple arm bag ball banana barn basket bat bath bed bee bell belt bench bike bird boat bone book boot bottle bowl box branch bread brick bridge broom brush bucket bus bush cake camera candle cap car card cart cat
chain chair chalk cheese chest church circle clock cloud coat coin comb cow crab crown cube cup curtain desk dish dog doll door dress drum duck ear egg engine envelope eye face fan farm feather fence fish flag floor flower flute
foot fork fox frog fruit game gate glove goat grape grass hair hand hat head heart hill horse house jar jeep jug juice kettle key king kite knee knife knot lamp leaf leg lemon letter lid line lion lip lock map mask match
milk monkey moon mouse mouth mug nail neck nest net nose nut onion orange oven pan paper pear pen pie pig pin pipe plane plant plate pocket pot potato pump purse queen rabbit rain ring road rock roof room root rope rose ruler
sail salt saw scarf school screw sea seed sheep shelf ship shirt skirt sky sled snake snow sock soup spoon square stamp star stem stick stone stool store street string sugar suit sun table tail thread throat thumb ticket
toe tongue tooth town train tray tree truck tub umbrella vase vest violin wagon wall watch water wave wheel whip whistle wing wire worm""".split()
NOUNS = [n for n in NOUNS if n not in HELD]
ADJ = "big small old new round square tall short flat soft hard wooden paper metal glass tiny long wide thin thick heavy light".split()
COLOURS = [c for c in u.COLORS + "purple orange grey gold silver".split() if c not in HELD]
NAMES = [n for n in "tom ben sam anna lily max mia jack emma noah leo zoe amy dana cora ella fred hank paul quinn sue una yara".split()]
# verb -> things that go with it
VERBS = dict(
    wearing="hat coat scarf sock glove belt dress shirt cap boot vest mask watch ring helmet sweater skirt suit tie crown".split(),
    eating="apple bread cake rice soup pizza egg cheese grape banana pear melon salad cookie pie noodle nut bean".split(),
    drinking="water milk juice tea coffee soda cocoa".split(),
    reading="book letter map poem story sign note paper magazine card".split(),
    holding=NOUNS, carrying=NOUNS, washing="car dish dog shirt floor cup window plate sock boat".split(),
    riding="bike horse bus train boat sled pony truck wagon camel".split(), playing="ball piano drum game flute chess violin whistle".split(),
    building="house wall tower bridge fort shed boat nest".split(), watching="movie game show bird fish train cloud star".split(),
    drawing="tree house cat star flower horse face sun moon boat".split(), making="cake soup bed card toast boat kite hat".split(),
    buying="bread apple toy lamp chair milk ticket flag coat bowl".split(),
)
VERBS = {v: [x for x in xs if x not in HELD] for v, xs in VERBS.items()}
NUM = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split() + [
    "twenty one", "twenty two", "twenty three", "twenty four", "twenty five"]
TALK = [
    (["how is your day going?", "how's your day going?", "how's your day?", "how was your day?", "how are you today?", "how are you doing today?", "how's it going?"], "i am doing well thank you"),
    (["my day is going well.", "i had a good day.", "my day was great.", "i am having a nice day.", "today is a good day."], "that is good to hear"),
    (["my day is going badly.", "i had a bad day.", "my day was awful.", "today is a bad day."], "i am sorry to hear that"),
    (["it is nice to talk to you.", "i like talking with you.", "it's good to talk to you."], "i like talking with you too"),
    (["what's up?", "what is new with you?"], "not much"),
]
plural = lambda n: n + ("es" if n.endswith(("s", "x", "ch", "sh")) else "s")
a_ = lambda n: ("an " if n[0] in "aeiou" else "a ") + n


def thing(g):
    n = g.choice(NOUNS)
    return f"{g.choice(ADJ)} {n}" if g.random() < 0.25 else n


def fact(g, kind=None):
    """(told, question, answer)"""
    kind = kind or g.choices(["colour", "doing", "plural", "yn_colour", "yn_doing", "who_doing"], [3, 3, 2, 2, 1, 1])[0]
    mine = g.random() < 0.5
    if kind == "colour":
        x, c = thing(g), g.choice(COLOURS)
        return (f"{'my' if mine else 'the'} {x} is {c}.", f"what color is {'my' if mine else 'the'} {x}?", f"{'your' if mine else 'the'} {x} is {c}")
    if kind == "doing":
        v = g.choice(list(VERBS)); x = g.choice(VERBS[v])
        return (f"i am {v} {a_(x)}.", f"what am i {v}?", f"you are {v} {a_(x)}")
    if kind == "who_doing":
        v = g.choice(list(VERBS)); x = g.choice(VERBS[v]); n = g.choice(NAMES)
        return (f"{n} is {v} {a_(x)}.", f"what is {n} {v}?", f"{n} is {v} {a_(x)}")
    if kind == "plural":
        x, c = plural(g.choice(NOUNS)), g.choice(COLOURS)
        return (f"{'my' if mine else 'the'} {x} are {c}.", f"what color are {'my' if mine else 'the'} {x}?", f"{'your' if mine else 'the'} {x} are {c}")
    if kind == "yn_colour":
        x, c = thing(g), g.choice(COLOURS); yes = g.random() < 0.5
        c2 = c if yes else g.choice([k for k in COLOURS if k != c])
        return (f"{'my' if mine else 'the'} {x} is {c}.", f"is {'my' if mine else 'the'} {x} {c2}?", "yes" if yes else "no")
    v = g.choice(list(VERBS)); x = g.choice(VERBS[v]); yes = g.random() < 0.5
    x2 = x if yes else g.choice([k for k in VERBS[v] if k != x])
    return (f"i am {v} {a_(x)}.", f"am i {v} {a_(x2)}?", "yes" if yes else "no")


def number(g):
    k = g.choice(["times", "yn_times", "yn_plus", "yn_times"])
    if k in ("times", "yn_times"):
        a, b = g.randrange(1, 6), g.randrange(1, 6); r = a * b
    else:
        a, b = g.randrange(0, 11), g.randrange(0, 11); r = a + b
    word = "times" if k.endswith("times") else "plus"
    if k == "times":
        return (f"{g.choice(['what is', 'how much is'])} {NUM[a]} times {NUM[b]}?", NUM[r])
    yes = g.random() < 0.5
    p = r if yes else g.choice([x for x in range(max(0, r - 3), min(25, r + 3) + 1) if x != r])
    q = f"is {NUM[a]} {word} {NUM[b]} {NUM[p]}?" if g.random() < 0.7 else f"{NUM[a]} {word} {NUM[b]} is {NUM[p]}. is that right?"
    return (q, "yes" if yes else "no")


def sentences():
    g = random.Random(20261217)
    one = []
    for _ in range(11000):
        told, q, ans = fact(g); one.append((f"{told} {q}", ans))
    one += [number(g) for _ in range(2200)]
    for qs, ans in TALK:
        for q in qs:
            one += [(q, ans)] * 10
    g.shuffle(one)
    pairs = [fact(g) for _ in range(3500)]
    heard = {w.strip(".?,") for q, _ in one for w in q.split()} | {w.strip(".?,") for t, q, _ in pairs for w in (t + " " + q).split()}
    bad = heard & HELD
    assert not bad, f"held-out words in the practice: {sorted(bad)[:8]}"
    return one, pairs


if __name__ == "__main__":
    one, pairs = sentences()
    flat = [it for told, asked, ans in pairs for it in ((told, "okay"), (asked, ans))]
    print(f"{len(one)} one-breath sentences, {len(pairs)} two-turn conversations", flush=True)
    for x in random.Random(1).sample(one, 8): print("   ", x)
    if "--count" not in sys.argv:
        import torch
        st = torch.load("data_p17r.pt")["stats"]; n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
        u.render(one, "und_gen", n, st)
        u.render(flat, "recall_gen_new", n, st)
        a = torch.load("data_recall.pt"); b = torch.load("data_recall_gen_new.pt")
        torch.save(dict(mels=list(a["mels"]) + list(b["mels"]), meta=list(a["meta"]) + list(b["meta"]), stats=a["stats"]), "data_recall_gen.pt")
        print(f"data_recall_gen.pt: {len(a['meta'])} + {len(b['meta'])} utterances\nGEN DONE", flush=True)
