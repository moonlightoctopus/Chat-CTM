"""MANY WORDS school (2026-12-09).  The tests with words the model never practised stay at 4-9% exact.  It practises only ~5800 words, few enough to learn them one by one.
Here ~30000 NEW words (more real ones, many more made-up ones) are heard once or twice each, half as "say a b." and half inside the understanding questions, so the way
to get them right is to spell what it hears.  Every word used by any test is kept out.
python build_und3.py [processes] [--count]  ->  data_und3.pt"""
import collections, os, random, re, sys, sysconfig
import build_und as u
import build_und2 as u2
import build_words as w


def more_real(limit=14000):
    """words from the comments and docstrings of the standard library AND the installed packages (build_words only reads the standard library)"""
    count = collections.Counter()
    for d, dirs, files in os.walk(sysconfig.get_paths()["stdlib"]):
        dirs[:] = [x for x in dirs if x not in ("__pycache__", "test", "tests", "idle_test")]
        for f in files:
            if not f.endswith(".py"): continue
            try: s = open(os.path.join(d, f), encoding="utf8", errors="ignore").read()
            except OSError: continue
            for block in re.findall(r'"""(.*?)"""', s, re.S) + re.findall(r"#\s(.*)", s):
                count.update(x for x in re.findall(r"(?<![\w.])([A-Za-z]{3,9})(?![\w(.])", block) if x.islower())
    ok = [x for x, n in count.most_common() if n >= 8 and re.search("[aeiouy]", x) and not re.search(r"(.)\1\1", x) and not re.search("[bcdfghjklmnpqrstvwxz]{4}", x)]
    return ok[:limit]


def sentences():
    practice, far = u2.vocab()
    _, out_words, new_words = u.say_words()
    banned = set(far) | set(out_words) | set(new_words) | set(u.NEW_WORDS) | {"say", "what", "who", "color", "has", "have", "does", "the", "and", "not", "yes", "name", "like", "you", "your"}
    g = random.Random(20261209)
    real = [x for x in more_real() if x not in banned]
    fake = w.made_up(g, 20000, banned | set(real) | set(practice))
    pool = sorted(set(real + fake)); g.shuffle(pool)
    train = []
    it = iter(pool)                                                        # walk through the pool so every word is heard at least once
    def nxt():
        nonlocal it
        try: return next(it)
        except StopIteration:
            g.shuffle(pool); it = iter(pool); return next(it)
    for _ in range(9000):
        ws = [nxt() for _ in range(g.choice((1, 2, 2, 3)))]
        train.append((f"say {' '.join(ws)}.", " ".join(ws)))
    m = u2.Maker(g, pool, True)                                            # test=True: every slot comes from the pool
    for fn, n in ((m.col, 2500), (m.who, 2500), (m.me, 2000)):
        for _ in range(n): train.append(fn())
    # nothing a test asks about may be practised
    heard = {x for q, _ in train for x in re.findall(r"[a-z]+", q)}
    assert not heard & set(far), "a far-test word is in the practice"
    assert not (heard & (set(out_words) | set(new_words) | set(u.NEW_WORDS))) - {"the"}, "a say-test word is in the practice"   # "the" is part of the question wording
    return train, len(real), len(fake), len(heard)


if __name__ == "__main__":
    train, nr, nf, nh = sentences()
    print(f"{len(train)} sentences | {nr} real + {nf} made-up words | {nh} different words heard", flush=True)
    for q, a in random.Random(4).sample(train, 8): print("   ", q, "->", a)
    if "--count" not in sys.argv:
        import torch
        u.render(train, "und3", int(sys.argv[1]) if len(sys.argv) > 1 else 8, torch.load("data_p17r.pt")["stats"])
        print("UND3 DONE", flush=True)
