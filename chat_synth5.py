"""Chat set v5 = v4 plus (a) the same question phrased several ways (so the net must understand the question, not match one
fixed wording) and (b) more small tasks that need a step: one more / one less, biggest of three, equals-check, subtract."""
import random
from chat_synth2 import NUM, cap
import chat_synth4

N = lambda k: NUM[k]
WRAP = ["Please, {q}", "Tell me, {q}", "Quick question: {q}", "I want to know, {q}", "Can you tell me, {q}", "Hey, {q}"]


def lower1(s): return s[0].lower() + s[1:]


def synth_pairs(seed=0, max_reply=96):
    r = random.Random(seed + 5)
    base = chat_synth4.synth_pairs(seed, max_reply)
    p = list(base)
    for q, a in base:                                   # paraphrase about half of them
        if r.random() < 0.5 and len(q) < 60: p.append((r.choice(WRAP).format(q=lower1(q)), a))
    for a in range(0, 20):
        p.append((r.choice(["What is one more than {a}?", "What is {a} and one more?"]).format(a=N(a)), f"One more than {N(a)} is {N(a + 1)}."))
        if a: p.append((r.choice(["What is one less than {a}?", "What is {a} take away one?"]).format(a=N(a)), f"One less than {N(a)} is {N(a - 1)}."))
    for _ in range(100):
        a, b, c = r.sample(range(0, 21), 3)
        p.append((f"Which is the biggest, {N(a)}, {N(b)} or {N(c)}?", f"{cap(N(max(a, b, c)))} is the biggest."))
        p.append((f"Which is the smallest, {N(a)}, {N(b)} or {N(c)}?", f"{cap(N(min(a, b, c)))} is the smallest."))
    for _ in range(100):
        a, b = r.randint(0, 9), r.randint(0, 9)
        c = a + b if r.random() < 0.5 else min(18, max(0, a + b + r.choice([-2, -1, 1, 2])))
        p.append((f"Is {N(a)} plus {N(b)} equal to {N(c)}?", ("Yes, " if a + b == c else "No, ") + f"{N(a)} plus {N(b)} is {N(a + b)}."))
    for _ in range(80):
        a = r.randint(3, 14); b = r.randint(0, a)
        p.append((f"Take {N(b)} away from {N(a)}.", f"{cap(N(a))} minus {N(b)} is {N(a - b)}."))
    seen, out = set(), []
    for q, a in p:
        if q not in seen and len(a) <= max_reply: seen.add(q); out.append((q, a))
    r.shuffle(out)
    return out


if __name__ == "__main__":
    ps = synth_pairs()
    print(len(ps), "prompts")
    for q, a in ps[:15]: print(q, "->", a)
