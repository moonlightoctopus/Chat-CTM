"""Chat set v12 = the v11 world with SHORT, plain replies like the toy model had ('hello', 'i am fine', 'five', 'paris', 'yes'): lower case, no punctuation, just the key words.
Why: every extra letter of a reply is another chance for a slip, and the toy model was fluent because its replies were tiny.  Prompts are unchanged (same audio still fits)."""
import re, random
import chat_synth11


def _plain(s): return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()
def _last(s): return _plain(s).split()[-1] if _plain(s) else s


def short(kind, q, a):
    p = _plain(a)
    if kind == "animal":
        if " says " in a: return _plain(a.split(" says ")[1])
        m = re.search(r"has (\w+) legs", a)
        if m: return m.group(1)
        if a.startswith("Yes") or a.startswith("No"): return p.split()[0]
        m = re.search(r"often (\w+)", a)
        if m: return m.group(1).lower()
    if kind == "kind": return p.split()[0]
    if kind == "color": return _last(a)
    if kind == "capital":
        if a.startswith("Yes") or a.startswith("No"): return p.split()[0]
        return _last(a)
    if kind == "opposite": return _last(a)
    if kind == "calendar":
        if a.startswith("There are"): return p.split()[2]
        return p
    if kind == "word":
        if re.search(r"has \w+ letters", a): return _plain(a.split(" has ")[1].split()[0])
        if " starts with " in a: return _last(a)
        if "," in a: return " ".join(a.strip(".").split(", "))
        return p
    if kind in ("bigger", "smaller", "after", "before", "sum2", "minus", "double", "biggest3", "count", "onemore"): return _last(a)
    if kind == "oddeven": return _last(a)
    return p


def gen(seed=0, max_reply=140):
    return [(k, q, short(k, q, a)) for k, q, a in chat_synth11.gen(seed, max_reply)]


def synth_pairs(seed=0, max_reply=140): return [(q, a) for _, q, a in gen(seed, max_reply)]


if __name__ == "__main__":
    from collections import Counter
    g = gen(1); print(len(g), "mean reply length", sum(len(a) for _, _, a in g) / len(g), "max", max(len(a) for _, _, a in g))
    seen = {}
    for k, q, a in g: seen.setdefault(k, (q, a))
    for k, (q, a) in sorted(seen.items()): print(f"{k:9s} {q!r} -> {a!r}")
    print("distinct replies over 20 seeds:", len({a for sd in range(1, 21) for _, _, a in gen(sd)}))
