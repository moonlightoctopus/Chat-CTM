"""Chat set v6: answers that TALK THEMSELVES THROUGH the task, like a child counting on fingers.
Why: the first letter of a reply is where all the work of answering has to happen.  If a reply begins with the answer, the whole
computation must happen before anything is said.  So every answer here
  1. restates the question's operands first (a copy: easy),
  2. works in tiny steps that only need the *successor* / *predecessor* of a number and an equality check
     ("Four plus three. Five is one, six is two, seven is three. It is seven."),
  3. then gives the result.
The reply text is fed back to the network letter by letter (efference copy), so each small step is read off its own earlier words.
Every operand combination is its own prompt, so held-out prompts contain genuinely unseen numbers / words / days."""
import random
from chat_synth2 import NUM, cap, DAYS, WORDS, CAPITALS, COLORS, OPP, SOUNDS, GREET, STATUS, IDENT, YESNO, NAMES
from chat_synth3 import EXTRA_GREET, EXTRA_STATUS, UNKNOWN_PLACES

N = lambda k: NUM[k]
WRAP = ["Please, {q}", "Tell me, {q}", "Quick question: {q}", "I want to know, {q}", "Can you tell me, {q}", "Hey, {q}"]


def lower1(s): return s[0].lower() + s[1:]


def steps(start, n, up=True):
    """'Five is one, six is two, seven is three.'  (n steps from start)"""
    parts = [f"{N(start + (i if up else -i))} is {N(i)}" for i in range(1, n + 1)]
    return (", ".join(parts)).capitalize() + "." if parts else ""


def gen(seed=0, max_reply=140):
    r = random.Random(seed)
    p = []                                                     # (kind, prompt, reply)
    add = lambda k, q, a: p.append((k, q, a))
    for a in range(0, 15):
        for b in range(0, 6):
            if a + b > 20: continue
            q = r.choice(["What is {a} plus {b}?", "How much is {a} plus {b}?", "Add {a} and {b}.", "{a} plus {b}, what is it?", "Tell me {a} plus {b}."]).format(a=N(a), b=N(b))
            add("sum2", q, f"{cap(N(a))} plus {N(b)}. " + (steps(a, b) + " " if b else "") + f"It is {N(a + b)}.")
    for a in range(1, 16):
        for b in range(0, min(a, 5) + 1):
            q = r.choice(["What is {a} minus {b}?", "Take {b} away from {a}.", "How much is {a} minus {b}?"]).format(a=N(a), b=N(b))
            add("minus", q, f"{cap(N(a))} minus {N(b)}. " + (steps(a, b, False) + " " if b else "") + f"It is {N(a - b)}.")
    for a in range(0, 9):
        for b in range(1, 4):
            for c in range(1, 4):
                q = r.choice(["What is {a} plus {b} plus {c}?", "Add {a}, {b} and {c}.", "How much is {a} plus {b} plus {c}?"]).format(a=N(a), b=N(b), c=N(c))
                add("sum3", q, f"{cap(N(a))} plus {N(b)} plus {N(c)}. {steps(a, b)} {steps(a + b, c)} It is {N(a + b + c)}.")
    for a in range(1, 9):
        add("double", r.choice(["What is double {a}?", "Double {a}.", "What is twice {a}?"]).format(a=N(a)), f"Double {N(a)}. {steps(a, a)} It is {N(2 * a)}.")
    for a in range(0, 20):
        add("onemore", r.choice(["What is one more than {a}?", "What is {a} and one more?"]).format(a=N(a)), f"One more than {N(a)} is {N(a + 1)}.")
        add("after", r.choice(["What comes after {a}?", "What number follows {a}?"]).format(a=N(a)), f"After {N(a)} comes {N(a + 1)}.")
        if a:
            add("onemore", r.choice(["What is one less than {a}?", "What is {a} take away one?"]).format(a=N(a)), f"One less than {N(a)} is {N(a - 1)}.")
            add("after", f"What comes before {N(a)}?", f"Before {N(a)} comes {N(a - 1)}.")
        if a < 19: add("after", f"What is between {N(a)} and {N(a + 2)}?", f"Between {N(a)} and {N(a + 2)} comes {N(a + 1)}.")
    for _ in range(80):
        a, b = r.sample(range(0, 21), 2)
        big = r.random() < 0.5
        q = r.choice(["Which is bigger, {a} or {b}?", "Which is larger, {a} or {b}?"] if big else ["Which is smaller, {a} or {b}?", "Which is less, {a} or {b}?"]).format(a=N(a), b=N(b))
        w, l = (max(a, b), min(a, b)) if big else (min(a, b), max(a, b))
        add("bigger", q, f"{cap(N(a))} or {N(b)}. {cap(N(w))} is {'bigger' if big else 'smaller'} than {N(l)}.")
    for _ in range(40):
        a, b = r.sample(range(0, 21), 2)
        add("bigger", f"Is {N(a)} bigger than {N(b)}?", f"{cap(N(a))} and {N(b)}. " + ("Yes, " if a > b else "No, ") + f"{N(a)} is {'bigger' if a > b else 'smaller'} than {N(b)}.")
    for _ in range(50):
        a, b, c = r.sample(range(0, 21), 3)
        add("biggest3", f"Which is the biggest, {N(a)}, {N(b)} or {N(c)}?", f"{cap(N(a))}, {N(b)} or {N(c)}. {cap(N(max(a, b, c)))} is the biggest.")
        add("biggest3", f"Which is the smallest, {N(a)}, {N(b)} or {N(c)}?", f"{cap(N(a))}, {N(b)} or {N(c)}. {cap(N(min(a, b, c)))} is the smallest.")
    for a in range(0, 21):
        add("oddeven", f"Is {N(a)} odd or even?", f"{cap(N(a))}. {cap(N(a))} is {'even' if a % 2 == 0 else 'odd'}.")
    for a in range(0, 8):
        for b in range(a + 2, min(a + 6, 13)): add("count", f"Count from {N(a)} to {N(b)}.", ", ".join(N(k) for k in range(a, b + 1)).capitalize() + ".")
    for a in range(3, 11): add("count", f"Count down from {N(a)}.", ", ".join(N(k) for k in range(a, -1, -1)).capitalize() + ".")
    for i, d in enumerate(DAYS):
        for k in (1, 2, 3):
            add("day", f"What day is {N(k)} days after {d}?" if k > 1 else f"What day is one day after {d}?",
                f"{d} plus {N(k)}. " + ", ".join(f"{DAYS[(i + j) % 7]} is {N(j)}" for j in range(1, k + 1)) + f". It is {DAYS[(i + k) % 7]}.")
        add("day", f"What day comes before {d}?", f"Before {d} comes {DAYS[(i - 1) % 7]}.")
    for w in WORDS + "red blue green dog sun moon star fish bird tree book".split():
        add("spell", f"Spell {w}.", ", ".join(w) + ".")
        add("spell", r.choice(["Repeat after me: {w}.", "Say {w}."]).format(w=w), f"{cap(w)}.")
        add("spell", f"How many letters are in {w}?", f"{cap(w)}. {cap(w)} has {N(len(w))} letters." if len(w) < len(NUM) else "A lot.")
    for c, k in CAPITALS.items():
        add("fact", r.choice(["What is the capital of {c}?", "Tell me the capital of {c}."]).format(c=c), f"{c}. The capital of {c} is {k}.")
        add("fact", f"Is {k} the capital of {c}?", f"{k} and {c}. Yes, {k} is the capital of {c}.")
        o = r.choice([x for x in CAPITALS.values() if x != k])
        add("fact", f"Is {o} the capital of {c}?", f"{o} and {c}. No, the capital of {c} is {k}.")
    for c in UNKNOWN_PLACES: add("fact", f"What is the capital of {c}?", f"{c}. I do not know that one yet.")
    for o, c in COLORS.items():
        add("fact", f"What color is {o}?", f"{cap(o)}. {cap(o)} is {c}.")
        add("fact", f"Is {o} {c}?", f"{cap(o)} and {c}. Yes, {o} is {c}.")
        o2 = r.choice([x for x in COLORS.values() if x != c])
        add("fact", f"Is {o} {o2}?", f"{cap(o)} and {o2}. No, {o} is {c}.")
    for a, s in SOUNDS.items():
        add("fact", f"What sound does a {a} make?", f"A {a}. A {a} says {s}.")
        s2 = r.choice([x for x in SOUNDS.values() if x != s])
        add("fact", f"Does a {a} say {s2}?", f"A {a} and {s2}. No, a {a} says {s}.")
    for o, c in OPP.items(): add("fact", f"What is the opposite of {o}?", f"{cap(o)}. The opposite of {o} is {c}.")
    for q, a in GREET + EXTRA_GREET + STATUS + EXTRA_STATUS + IDENT + YESNO: add("chat", q, a)
    for n in NAMES:
        add("chat", f"My name is {n}.", f"Nice to meet you, {n}!")
        add("chat", f"I am {n}.", f"Nice to meet you, {n}!")
    out = list(p)
    for k, q, a in p:                                            # paraphrase a share of the short prompts
        if k not in ("chat",) and r.random() < 0.35 and len(q) < 60: out.append((k, r.choice(WRAP).format(q=lower1(q)), a))
    seen, res = set(), []
    for k, q, a in out:
        if q not in seen and len(a) <= max_reply: seen.add(q); res.append((k, q, a))
    r.shuffle(res)
    return res


def synth_pairs(seed=0, max_reply=140):
    import os
    if os.environ.get("SYNTH_SEEDS"):                         # a much larger set: union of several generator seeds (more number/wording combinations)
        try:
            import torch; held = {q for _, q, _ in torch.load('exam.pt')['items']}
        except Exception: held = set()
        seen, out = set(held), []
        for sd in [int(x) for x in os.environ["SYNTH_SEEDS"].split(",")]:
            for _, q, a in gen(sd, max_reply):
                if q not in seen: seen.add(q); out.append((q, a))
        return out
    return [(q, a) for _, q, a in gen(seed, max_reply)]


if __name__ == "__main__":
    ps = gen()
    print(len(ps), "prompts; max reply", max(len(a) for _, _, a in ps), "mean", sum(len(a) for _, _, a in ps) / len(ps))
    for k, q, a in ps[:14]: print(f"[{k}] {q} -> {a}")
    from collections import Counter
    print(Counter(k for k, _, _ in ps))
