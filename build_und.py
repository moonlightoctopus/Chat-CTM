"""UNDERSTANDING school (2026-12-06, user: "it does need a good understanding of what it is doing").

Short spoken exercises whose answer depends on WHAT WAS JUST SAID, with the content drawn at random, so the answer cannot be
recalled from the sound of a familiar question:
  col   "the ball is red and the cup is blue. what color is the cup?" -> "the cup is blue"   / "what is blue?" -> "the cup"
  who   "tom has a cat and mia has a dog. who has the dog?" -> "mia"                          / "what does tom have?" -> "a cat"
  me    "my name is leo. what is my name?" -> "your name is leo"   (also i like / i have / my X is)
  yn    "the hat is green. is the hat red?" -> "no"
  say   "say window" -> "window",  "say red door" -> "red door"
  pick  "dog, cup, rain. say the last word." -> "rain"

Never-practised tests (separate files): for col / who some (thing, colour) and (name, animal) PAIRS never occur in practice at all;
for say 40 words are never practised on command (und_say) and some words never occur in any practice sentence (und_new).

python build_und.py            : write the sentences and render them with Piper (N parallel processes) -> data_und.pt + data_und_*.pt
python build_und.py --count    : only count the sentences
"""
import json, os, random, re, subprocess, sys, time

COLORS = "red blue green yellow black white pink brown".split()
THINGS = "ball cup hat box bag book car bed chair door key shoe kite drum lamp sock".split()
ANIMALS = "cat dog fish bird cow pig horse duck frog bear lion sheep".split()
NAMES = "tom ben sam anna lily max mia jack emma noah leo zoe".split()
FOODS = "apples bread cake rice milk soup pizza eggs cheese grapes".split()
NEW_WORDS = ("window pencil garden rocket blanket candle ladder button pillow basket mirror carrot hammer island jacket "
             "kettle magnet napkin orange parrot puzzle ribbon saddle teapot turtle violin wagon walnut whistle zipper").split()


def held(a_list, b_list, a, b):
    """the (a, b) pairs that NEVER occur in practice (about one in seven)"""
    return (a_list.index(a) * 3 + b_list.index(b)) % 7 == 0


def clean(s): return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()


def col_item(g, test):
    while True:
        o1, o2 = g.sample(THINGS, 2); c1, c2 = g.sample(COLORS, 2); i = g.randrange(2)
        o, c = (o1, c1) if i == 0 else (o2, c2)
        h = (held(THINGS, COLORS, o1, c1), held(THINGS, COLORS, o2, c2))
        if (not test and any(h)) or (test and not h[i]): continue
        s = f"the {o1} is {c1} and the {o2} is {c2}."
        if g.random() < 0.6: return f"{s} what color is the {o}?", f"the {o} is {c}"
        return f"{s} what is {c}?", f"the {o}"


def who_item(g, test):
    while True:
        n1, n2 = g.sample(NAMES, 2); a1, a2 = g.sample(ANIMALS, 2); i = g.randrange(2)
        n, a = (n1, a1) if i == 0 else (n2, a2)
        h = (held(NAMES, ANIMALS, n1, a1), held(NAMES, ANIMALS, n2, a2))
        if (not test and any(h)) or (test and not h[i]): continue
        s = f"{n1} has a {a1} and {n2} has a {a2}."
        if g.random() < 0.5: return f"{s} who has the {a}?", n
        return f"{s} what does {n} have?", f"a {a}"


def me_items():
    out = [(f"my name is {n}. what is my name?", f"your name is {n}") for n in NAMES]
    out += [(f"i like {f}. what do i like?", f"you like {f}") for f in FOODS]
    out += [(f"i have a {a}. what do i have?", f"you have a {a}") for a in ANIMALS]
    out += [(f"my {t} is {c}. what color is my {t}?", f"your {t} is {c}") for t in THINGS for c in COLORS]
    return out


def yn_item(g, test):
    yes = g.random() < 0.5
    if g.random() < 0.6:
        while True:
            t, c = g.choice(THINGS), g.choice(COLORS)
            if held(THINGS, COLORS, t, c) == test: break
        q = c if yes else g.choice([x for x in COLORS if x != c])
        return f"the {t} is {c}. is the {t} {q}?", "yes" if yes else "no"
    while True:
        n, a = g.choice(NAMES), g.choice(ANIMALS)
        if held(NAMES, ANIMALS, n, a) == test: break
    q = a if yes else g.choice([x for x in ANIMALS if x != a])
    return f"{n} has a {a}. does {n} have a {q}?", "yes" if yes else "no"


def say_words():
    """command vocabulary: the content words above + the words the model already hears in its question world"""
    import chat_synth21 as m
    heard = set()
    for q, a in m.synth_pairs(): heard.update(re.findall(r"[a-z]+", q.lower()))
    pool = sorted({w for w in heard if 3 <= len(w) <= 8} | set(COLORS + THINGS + ANIMALS + FOODS + NAMES))
    pool = [w for w in pool if w != "say" and w not in NEW_WORDS]
    g = random.Random(99); out = g.sample(pool, 40); rest = [w for w in pool if w not in out]
    return rest, sorted(out), sorted(w for w in NEW_WORDS if w not in heard)


def pick_item(g, words):
    w = g.sample(words, 3); first = g.random() < 0.5
    return f"{w[0]}, {w[1]}, {w[2]}. say the {'first' if first else 'last'} word.", w[0] if first else w[2]


def sentences():
    """-> (train list of (prompt, reply), dict name -> test list)"""
    g = random.Random(20261206); words, out_words, new_words = say_words(); train = []
    for fn, n in ((col_item, 6000), (who_item, 4800), (yn_item, 1800)):     # (yes/no only has ~2300 different practice sentences)
        seen, tries = set(), 0
        while len(seen) < n:
            q, a = fn(g, False); tries += 1
            if tries > 100 * n: raise SystemExit(f"{fn.__name__}: only {len(seen)} different sentences exist, {n} asked for")
            if q not in seen: seen.add(q); train.append((q, a))
    train += me_items() * 8
    train += [(f"say {w}.", w) for w in words] * max(1, round(3000 / len(words)))
    train += [(f"say {a} {b}.", f"{a} {b}") for a, b in (g.sample(words, 2) for _ in range(3000))]
    train += [pick_item(g, words) for _ in range(2600)]
    tg = random.Random(777); trained_q = {clean(q) for q, _ in train}
    def fresh(fn, n):
        out, seen = [], set()
        while len(out) < n:
            q, a = fn()
            if clean(q) not in trained_q and q not in seen: seen.add(q); out.append((q, a))
        return out
    tests = dict(
        col=fresh(lambda: col_item(tg, True), 200),
        who=fresh(lambda: who_item(tg, True), 200),
        yn=fresh(lambda: yn_item(tg, True), 120),
        say=[(f"say {w}.", w) for w in out_words] * 2 + fresh(lambda: (lambda w: (f"say {w[0]} {w[1]}.", f"{w[0]} {w[1]}"))(tg.sample(words, 2)), 80),
        new=[(f"say {w}.", w) for w in new_words],
        pick=fresh(lambda: pick_item(tg, words), 120))
    return train, tests


def render(pairs, name, nproc, stats=None):
    """Piper renders (one random voice setting per sentence) in nproc parallel processes, then data_pipeline.build assembles the file"""
    import torch, data_pipeline as dp
    from chat_synth2 import speakable
    g = random.Random(len(pairs) * 31 + 5); wd = "wav_" + name; os.makedirs(wd, exist_ok=True)
    rows = [(f"p{i}_v0", f"piper:{g.uniform(0.45, 0.95):.2f}", round(g.uniform(-1.0, 3.0), 2), speakable(q)) for i, (q, a) in enumerate(pairs)]
    py = os.path.join(os.path.expanduser("~"), "venv_piper", "Scripts", "python.exe"); t0 = time.time(); ps = []
    for k in range(nproc):
        tsv = os.path.join(wd, f"_part{k}.tsv")
        with open(tsv, "w", encoding="utf8") as f:
            for r in rows[k::nproc]: f.write("\t".join(map(str, r)) + "\n")
        ps.append(subprocess.Popen([py, "gen_piper.py", tsv, wd], stdout=subprocess.DEVNULL))
    for p in ps:
        if p.wait() != 0: raise SystemExit("a voice process failed")
    meta = [dict(id=r[0], pair=i, tag="v0", reply=a, prompt=q) for i, (r, (q, a)) in enumerate(zip(rows, pairs))]
    mels = [torch.from_numpy(dp.logmel(os.path.join(wd, m["id"] + ".wav"))) for m in meta]
    if stats is None:
        allm = torch.cat(mels); stats = dict(mean=allm.mean(0), std=allm.std(0) + 1e-3, floor=allm.min(0).values)
    torch.save(dict(mels=[m.half() for m in mels], meta=meta, stats=stats), f"data_{name}.pt")
    ln = torch.tensor([len(m) for m in mels]).float()
    print(f"data_{name}.pt: {len(mels)} utterances, frames mean {ln.mean():.0f} max {ln.max():.0f}, {os.path.getsize(f'data_{name}.pt') / 1e6:.0f} MB, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    train, tests = sentences()
    print("train", len(train), "| tests", {k: len(v) for k, v in tests.items()})
    for q, a in random.Random(1).sample(train, 12): print("   ", q, "->", a)
    if "--count" not in sys.argv:
        import torch
        main = torch.load("data_p17r.pt")["stats"]                       # the same sound normalisation as the training data, so every program reads these files alike
        nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 6
        for k, v in tests.items(): render(v, "und_" + k, min(4, nproc), main)
        render(train, "und", nproc, main)
        print("UND DONE", flush=True)
