"""Chat set v8: SKILL PRACTICE with DIRECT answers (no worked steps) and a built-in generalisation test.
Each skill is practised on its own (counting on, counting back, adding, taking away, doubling, comparing, odd/even).  A fixed share of the
operand combinations (about 1 in HOLD) is never produced by gen() - held() returns exactly those, so a model's skill can be tested on
combinations it has never practised.  Nothing here tells the network HOW to do a skill; it only supplies the exercises."""
import random, zlib
from chat_synth2 import NUM, cap

N = lambda k: NUM[k]
HOLD = 6
WRAP = ["Please, {q}", "Tell me, {q}", "Quick question: {q}", "I want to know, {q}", "Can you tell me, {q}", "Hey, {q}"]


def is_held(kind, *ops): return zlib.crc32((kind + str(ops)).encode()) % HOLD == 0


def items():
    """All (kind, [prompt templates], reply, operands) before holding any out."""
    out = []
    for a in range(0, 21):
        out.append(("after", ["What comes after {a}?", "What number follows {a}?", "What is one more than {a}?", "{a} and one more is what?"], f"{cap(N(a + 1))}.", (a,), {"a": N(a)})) if a < 20 else None
        if a: out.append(("before", ["What comes before {a}?", "What is one less than {a}?", "What is {a} take away one?"], f"{cap(N(a - 1))}.", (a,), {"a": N(a)}))
        out.append(("oddeven", ["Is {a} odd or even?", "Is {a} even or odd?"], f"{cap(N(a))} is {'even' if a % 2 == 0 else 'odd'}.", (a,), {"a": N(a)}))
    for a in range(0, 11):
        for b in range(0, 11):
            out.append(("sum2", ["What is {a} plus {b}?", "How much is {a} plus {b}?", "Add {a} and {b}.", "{a} plus {b}, what is it?"], f"{cap(N(a + b))}.", (a, b), {"a": N(a), "b": N(b)}))
    for a in range(0, 21):
        for b in range(0, min(a, 10) + 1):
            out.append(("minus", ["What is {a} minus {b}?", "Take {b} away from {a}.", "How much is {a} minus {b}?"], f"{cap(N(a - b))}.", (a, b), {"a": N(a), "b": N(b)}))
    for a in range(0, 11):
        out.append(("double", ["What is double {a}?", "Double {a}.", "What is twice {a}?"], f"{cap(N(2 * a))}.", (a,), {"a": N(a)}))
    for a in range(0, 21):
        for b in range(0, 21):
            if a == b: continue
            out.append(("bigger", ["Which is bigger, {a} or {b}?", "Which is larger, {a} or {b}?"], f"{cap(N(max(a, b)))}.", (a, b), {"a": N(a), "b": N(b)}))
            out.append(("smaller", ["Which is smaller, {a} or {b}?", "Which is less, {a} or {b}?"], f"{cap(N(min(a, b)))}.", (a, b), {"a": N(a), "b": N(b)}))
    return out


def _build(seed, held_wanted):
    r = random.Random(seed)
    res = []
    for kind, temps, reply, ops, fill in items():
        if is_held(kind, *ops) != held_wanted: continue
        for _ in range(2 if not held_wanted else 1):
            q = r.choice(temps).format(**fill)
            if r.random() < 0.3: q = r.choice(WRAP).format(q=q[0].lower() + q[1:])
            res.append((kind, q, reply))
    r.shuffle(res)
    return res


def gen(seed=0, max_reply=140):
    import os
    g = _build(seed, False)
    t = int(os.environ.get('SKILL_TINY', '0'))
    return sorted(g, key=lambda x: x[1])[:t] if t else g               # practice exercises (held-out combinations never appear)
def held(seed=0): return _build(1000 + seed, True)                       # the same skills on operand combinations never practised


if __name__ == "__main__":
    g, h = gen(1), held(1)
    from collections import Counter
    print(len(g), "practice,", len(h), "held-out"); print(Counter(k for k, _, _ in h))
    for x in g[:4] + h[:4]: print(x)
