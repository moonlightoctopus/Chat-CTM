"""WORD VARIETY for repeating (2026-12-07): "say <word>" with thousands of DIFFERENT words, each spoken once or twice, so the model cannot memorise word by word and has to
repeat what it hears.  Words: lowercase words that occur in the English comments / docstrings of the local Python library (no download), plus made-up words from simple
syllables.  Every word of the repeating tests (data_und_say: 40 held-out words; data_und_new) is left out.   python build_words.py [processes]  -> data_und_words.pt"""
import collections, os, random, re, sys, sysconfig
import build_und as u


def library_words(limit=5200):
    root = sysconfig.get_paths()["stdlib"]; count = collections.Counter()
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in ("site-packages", "__pycache__", "test", "tests", "idle_test")]
        for f in files:
            if not f.endswith(".py"): continue
            try: s = open(os.path.join(d, f), encoding="utf8", errors="ignore").read()
            except OSError: continue
            for block in re.findall(r'"""(.*?)"""', s, re.S) + re.findall(r"#\s(.*)", s):
                count.update(w for w in re.findall(r"(?<![\w.])([A-Za-z]{3,9})(?![\w(.])", block) if w.islower())
    ok = [w for w, n in count.most_common() if n >= 3 and re.search("[aeiouy]", w) and not re.search(r"(.)\1\1", w) and not re.search("[bcdfghjklmnpqrstvwxz]{4}", w)]
    return ok[:limit]


def made_up(g, n, taken):
    on = "b d f g h j k l m n p r s t v w z bl br dr fl gr pl sl st tr sh ch".split(); vo = "a e i o u a e i o u ee oo ai oa".split(); co = ["", "", "", "n", "t", "p", "m", "k", "d", "g", "s", "l", "sh", "ng"]
    out = set()
    while len(out) < n:
        w = "".join(g.choice(on) + g.choice(vo) + g.choice(co) for _ in range(g.choice((1, 2, 2))))
        if 3 <= len(w) <= 9 and w not in taken: out.add(w)
    return sorted(out)


def sentences():
    g = random.Random(31337); _, out_words, new_words = u.say_words(); banned = set(out_words) | set(new_words) | set(u.NEW_WORDS) | {"say"}
    real = [w for w in library_words() if w not in banned]; fake = made_up(g, 2500, banned | set(real)); words = real + fake
    pairs = [(f"say {w}.", w) for w in words] + [(f"say {w}.", w) for w in g.sample(real, min(2000, len(real)))]
    pairs += [(f"say {a} {b}.", f"{a} {b}") for a, b in (g.sample(words, 2) for _ in range(2500))]
    return pairs, len(real), len(fake)


if __name__ == "__main__":
    import torch
    pairs, nr, nf = sentences()
    print(f"{len(pairs)} sentences, {nr} real words, {nf} made-up words | e.g.", [p[1] for p in random.Random(2).sample(pairs, 12)], flush=True)
    if "--count" not in sys.argv:
        u.render(pairs, "und_words", int(sys.argv[1]) if len(sys.argv) > 1 else 11, torch.load("data_p17r.pt")["stats"])
        print("WORDS DONE", flush=True)
