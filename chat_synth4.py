"""Chat set v4: mildly complex prompts that need a small procedure, with the reply 'showing the working'.
The reply text doubles as the network's scratchpad: it is fed back to the network one character at a time (efference copy),
so 'two plus three is five, five plus one is six' lets it do a multi-step task one small step at a time, like a person
talking themselves through a sum.  Every combination is its own prompt, so the held-out split contains genuinely unseen
numbers / words / days, i.e. the model has to have learned the procedure, not the answer."""
import random
from chat_synth2 import NUM, cap, DAYS, WORDS, CAPITALS, COLORS, OPP, SOUNDS
import chat_synth3

N = lambda k: NUM[k]


def synth_pairs(seed=0, max_reply=96, keep_v3=True):
    r = random.Random(seed)
    p = []
    # 1. three-term sums, worked step by step
    for _ in range(160):
        a, b, c = r.randint(0, 9), r.randint(0, 9), r.randint(0, 6)
        t = r.choice(["What is {a} plus {b} plus {c}?", "Add {a}, {b} and {c}.", "How much is {a} plus {b} plus {c}?"])
        p.append((t.format(a=N(a), b=N(b), c=N(c)), f"{cap(N(a))} plus {N(b)} is {N(a + b)}, {N(a + b)} plus {N(c)} is {N(a + b + c)}."))
    # 2. take away then add
    for _ in range(80):
        a, b, c = r.randint(3, 12), r.randint(0, 3), r.randint(0, 6)
        p.append((f"What is {N(a)} minus {N(b)} plus {N(c)}?", f"{cap(N(a))} minus {N(b)} is {N(a - b)}, {N(a - b)} plus {N(c)} is {N(a - b + c)}."))
    # 3. double / half / twice
    for a in range(1, 13):
        p.append((r.choice(["What is double {a}?", "Double {a}.", "What is twice {a}?"]).format(a=N(a)), f"{cap(N(a))} and {N(a)} is {N(2 * a)}."))
        p.append((r.choice(["What is half of {b}?", "Half of {b}?"]).format(b=N(2 * a)), f"Half of {N(2 * a)} is {N(a)}."))
    # 4. comparisons
    for _ in range(120):
        a, b = r.sample(range(0, 21), 2)
        big = r.random() < 0.5
        q = r.choice(["Which is bigger, {a} or {b}?", "Which is larger, {a} or {b}?"] if big else ["Which is smaller, {a} or {b}?", "Which is less, {a} or {b}?"])
        w, l = (max(a, b), min(a, b)) if big else (min(a, b), max(a, b))
        p.append((q.format(a=N(a), b=N(b)), f"{cap(N(w))} is {'bigger' if big else 'smaller'} than {N(l)}."))
    for _ in range(60):
        a, b = r.sample(range(0, 21), 2)
        p.append((f"Is {N(a)} bigger than {N(b)}?", ("Yes, " if a > b else "No, ") + f"{N(a)} is {'bigger' if a > b else 'smaller'} than {N(b)}."))
    # 5. odd or even
    for a in range(0, 21):
        p.append((f"Is {N(a)} odd or even?", f"{cap(N(a))} is {'even' if a % 2 == 0 else 'odd'}."))
    # 6. counting up / down / between
    for a in range(0, 8):
        for b in range(a + 2, min(a + 6, 13)):
            p.append((f"Count from {N(a)} to {N(b)}.", ", ".join(N(k) for k in range(a, b + 1)).capitalize() + "."))
    for a in range(3, 11):
        p.append((f"Count down from {N(a)}.", ", ".join(N(k) for k in range(a, -1, -1)).capitalize() + "."))
    # 7. what comes before / after / between
    for a in range(0, 20):
        p.append((f"What comes after {N(a)}?", f"{cap(N(a + 1))} comes after {N(a)}."))
        if a: p.append((f"What comes before {N(a)}?", f"{cap(N(a - 1))} comes before {N(a)}."))
    for a in range(0, 19):
        p.append((f"What is between {N(a)} and {N(a + 2)}?", f"{cap(N(a + 1))} is between {N(a)} and {N(a + 2)}."))
    # 8. spelling and echo
    for w in WORDS + "red blue green dog sun moon star fish bird tree book".split():
        p.append((f"Spell {w}.", ", ".join(w) + "."))
        p.append((r.choice(["Repeat after me: {w}.", "Say {w} twice."]), None))
        q = p[-1][0].format(w=w)
        p[-1] = (q, f"{cap(w)}." if q.startswith("Repeat") else f"{cap(w)}, {w}.")
        p.append((f"How many letters are in {w}?", f"{cap(w)} has {N(len(w))} letters." if len(w) < len(NUM) else "A lot."))
    # 9. days, two steps
    for i, d in enumerate(DAYS):
        for k in (2, 3):
            seq = [DAYS[(i + j) % 7] for j in range(1, k + 1)]
            p.append((f"What day is {N(k)} days after {d}?", f"{seq[0]}, then {seq[1]}." + (f" Then {seq[2]}." if k == 3 else "") + f" It is {seq[-1]}."))
        p.append((f"What day comes before {d}?", f"{DAYS[(i - 1) % 7]} comes before {d}."))
    # 10. facts + yes/no with a reason
    for c, k in CAPITALS.items():
        p.append((f"Is {k} the capital of {c}?", f"Yes, {k} is the capital of {c}."))
        o = r.choice([x for x in CAPITALS.values() if x != k])
        p.append((f"Is {o} the capital of {c}?", f"No, the capital of {c} is {k}."))
    for o, c in COLORS.items():
        p.append((f"Is {o} {c}?", f"Yes, {o} is {c}."))
        o2 = r.choice([x for x in COLORS.values() if x != c])
        p.append((f"Is {o} {o2}?", f"No, {o} is {c}."))
    for a, s in SOUNDS.items():
        p.append((f"Does a {a} say {s}?", f"Yes, a {a} says {s}."))
        s2 = r.choice([x for x in SOUNDS.values() if x != s])
        p.append((f"Does a {a} say {s2}?", f"No, a {a} says {s}."))
    for o, c in OPP.items():
        p.append((f"If something is not {o}, what is it?", f"It is {c}."))
    p = [(q, a) for q, a in p if a and len(a) <= max_reply]
    if keep_v3: p += chat_synth3.synth_pairs(seed)
    seen, out = set(), []
    for q, a in p:
        if q not in seen: seen.add(q); out.append((q, a))
    r.shuffle(out)
    return out


if __name__ == "__main__":
    ps = synth_pairs()
    print(len(ps), "prompts; max reply", max(len(a) for _, a in ps), "mean", sum(len(a) for _, a in ps) / len(ps))
    for q, a in ps[:25]: print(q, "->", a)
