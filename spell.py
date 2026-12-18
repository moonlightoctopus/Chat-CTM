"""Spelling correction for what the model SAYS (display only: the model's own state is not touched).
The ear writes unfamiliar words by sound ('windo', 'sult', 'brosh'); a word that is not a word is replaced by the closest real one.
Words the model has practised (training replies and prompts) are preferred; the English list data_dict_en.txt (the laptop's /usr/share/dict/american-english)
is the fallback.  It never sees what the user typed.   fix(text) -> text"""
import collections, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = "data_p17r.pt data_p18.pt data_p19.pt data_p20.pt data_math.pt data_math2.pt data_und.pt data_und2.pt data_und_words.pt data_und3.pt data_und4.pt data_vocab.pt".split()
CACHE = os.path.join(HERE, "spell_words.json")
VOW = set("aeiouy")
_known = _dict = None
_bylen = {}


def _load():
    global _known, _dict
    if _known is not None: return
    if os.path.exists(CACHE): _known = collections.Counter(json.load(open(CACHE)))
    else:
        import torch
        c = collections.Counter()
        for f in SETS:
            p = os.path.join(HERE, f)
            if not os.path.exists(p): continue
            for x in torch.load(p, map_location="cpu")["meta"]:
                c.update(re.findall(r"[a-z']+", (x["prompt"] + " " + x["reply"]).lower()))
        _known = c; json.dump(c, open(CACHE, "w"))
    _dict = set()
    p = os.path.join(HERE, "data_dict_en.txt")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8", errors="ignore"):
            w = line.strip().lower()
            if re.fullmatch(r"[a-z]+(?:'[a-z]+)?", w): _dict.add(w)
    for c in set(_known) | _dict:
        if len(c) >= 2: _bylen.setdefault(len(c), []).append(c)


def cost(a, b, limit):
    """edit distance in which the usual sound-to-letter slips are cheap: a vowel for a vowel, a silent / doubled letter, two letters swapped"""
    if abs(len(a) - len(b)) > 2: return 9.0
    def gap(w, i): return 0.6 if w[i] in VOW or w[i] in "hw" or (i and w[i] == w[i - 1]) else 1.0
    prev2 = None; prev = [0.0]
    for j in range(len(b)): prev.append(prev[-1] + gap(b, j))
    for i in range(1, len(a) + 1):
        cur = [prev[0] + gap(a, i - 1)]
        for j in range(1, len(b) + 1):
            x, y = a[i - 1], b[j - 1]
            sub = 0.0 if x == y else 0.5 if (x in VOW and y in VOW) or {x, y} in ({"c", "k"}, {"s", "z"}, {"s", "c"}, {"d", "t"}) else 1.0
            v = min(prev[j - 1] + sub, prev[j] + gap(a, i - 1), cur[j - 1] + gap(b, j - 1))
            if i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y: v = min(v, prev2[j - 2] + 0.7)
            cur.append(v)
        if min(cur) > limit: return 9.0
        prev2, prev = prev, cur
    return prev[-1]


def word(w):
    _load()
    if len(w) < 3 or w in _known or w in _dict or not w.isalpha(): return w
    limit = 1.0 if len(w) <= 4 else 1.6
    best = None                                        # one pool: a word the model has practised wins only near-ties (0.25)
    for n in (len(w) - 1, len(w), len(w) + 1):
        for c in _bylen.get(n, ()):
            if c[0] != w[0] and c[-1] != w[-1] and c[1:2] != w[1:2]: continue      # (cheap pre-filter)
            d = cost(w, c, limit)
            if d <= limit:
                key = (d + (0.0 if c in _known else 0.25) - (0.1 if c.startswith(w) else 0.0), c[0] != w[0], -_known.get(c, 0), c)
                if best is None or key < best: best = key
    return best[3] if best is not None else w


def fix(text):
    return re.sub(r"[a-z']+", lambda m: word(m.group(0)), text)


if __name__ == "__main__":
    import sys
    print(fix(" ".join(sys.argv[1:]) or "windo sult brosh modher hedtings imbeds"))
