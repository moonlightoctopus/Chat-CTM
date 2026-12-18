"""Chat set v3: built to test and encourage generalisation.
 - arithmetic with several phrasings, every (a,b) combination as its own prompt (train/held-out split picks unseen combos)
 - several paraphrases per intent (greetings, how-are-you, names, facts)
 - facts about things it was never taught get an honest 'I do not know that one yet.'"""
import random
from chat_synth2 import (NUM, cap, GREET, STATUS, IDENT, YESNO, CAPITALS, SOUNDS, COLORS, OPP, DAYS, WORDS, NAMES, speakable)

UNKNOWN_PLACES = "Chile Nepal Iceland Brazil Turkey Mexico Finland Vietnam Morocco Thailand".split()
EXTRA_GREET = [("Hiya!", "Hello!"), ("Howdy!", "Hi there!"), ("Greetings!", "Hello to you!"), ("Hello, how are you?", "Hello! I am well, thanks."),
               ("Hi, how is it going?", "Hi! It is going well."), ("Good day!", "Good day to you!"), ("Hello again!", "Welcome back!"),
               ("Nice to meet you.", "Nice to meet you too!"), ("Have a nice day.", "You too!"), ("Take care.", "You take care too!")]
EXTRA_STATUS = [("How are you today?", "I am well today, thank you."), ("How do you do?", "I am doing well, thanks."),
                ("Are you well?", "Yes, I am well."), ("Are you happy?", "Yes, I am happy."), ("How is everything?", "Everything is going well."),
                ("What are you doing?", "I am listening to you."), ("Are you listening?", "Yes, I am listening.")]
MATH_T = ["What is {a} plus {b}?", "{a} plus {b}, what is it?", "How much is {a} plus {b}?", "Tell me {a} plus {b}.", "Add {a} and {b}."]
FACT_T = {"cap": ["What is the capital of {c}?", "Tell me the capital of {c}.", "Which city is the capital of {c}?"]}


def synth_pairs(seed=0, max_reply=48):
    r = random.Random(seed)
    p = list(GREET + EXTRA_GREET + STATUS + EXTRA_STATUS + IDENT + YESNO)
    for a in range(11):
        for b in range(11):
            t = r.choice(MATH_T)
            rep = f"That makes {NUM[a + b]}." if t.startswith("Add") else f"It is {NUM[a + b]}."
            p.append((t.format(a=NUM[a], b=NUM[b]), rep))
    sub = [(a, b) for a in range(11) for b in range(a + 1)]
    r.shuffle(sub)
    for a, b in sub[:45]: p.append((r.choice(["What is {a} minus {b}?", "{a} minus {b}, what is it?"]).format(a=NUM[a], b=NUM[b]), f"It is {NUM[a - b]}."))
    mul = [(a, b) for a in range(6) for b in range(6)]
    r.shuffle(mul)
    for a, b in mul[:28]: p.append((r.choice(["What is {a} times {b}?", "{a} times {b}, what is it?"]).format(a=NUM[a], b=NUM[b]), f"It is {NUM[a * b]}."))
    for n in range(2, 8): p.append((f"Count to {NUM[n]}.", ", ".join(cap(x) if i == 0 else x for i, x in enumerate(NUM[1:n + 1])) + "."))
    for c, k in CAPITALS.items():
        for t in r.sample(FACT_T["cap"], 2):
            p.append((t.format(c=c), f"{k} is the capital of {c}." if t.startswith("Which") else f"The capital of {c} is {k}."))
    for c in UNKNOWN_PLACES: p.append((r.choice(FACT_T["cap"]).format(c=c), "I do not know that one yet."))
    for a, s in SOUNDS.items():
        p.append((f"What sound does a {a} make?", f"A {a} says {s}.")); p.append((f"What does a {a} say?", f"A {a} says {s}."))
    for o, c in COLORS.items():
        p.append((f"What color is {o}?", f"{cap(o)} is {c}.")); p.append((f"Tell me the color of {o}.", f"{cap(o)} is {c}."))
    for o, c in OPP.items():
        p.append((f"What is the opposite of {o}?", f"The opposite of {o} is {c}.")); p.append((f"Tell me the opposite of {o}.", f"The opposite of {o} is {c}."))
    for i, d in enumerate(DAYS):
        p.append((f"What day comes after {d}?", f"{DAYS[(i + 1) % 7]} comes after {d}.")); p.append((f"Which day follows {d}?", f"{DAYS[(i + 1) % 7]} follows {d}."))
    for w in WORDS[:20]: p.append((f"Say {w}.", f"{cap(w)}."))
    for n in NAMES:
        p.append((f"My name is {n}.", f"Nice to meet you, {n}!")); p.append((f"I am {n}.", f"Nice to meet you, {n}!"))
    p = [(q, a) for q, a in p if len(a) <= max_reply]
    seen, out = set(), []
    for q, a in p:                                           # drop accidental duplicate prompts
        if q not in seen: seen.add(q); out.append((q, a))
    r.shuffle(out)
    return out
