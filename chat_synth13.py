"""Chat set v13: a TOY-SIZED but wider world (~350 exchanges, one wording each, short plain replies) - the toy recipe, grown.
The toy model (45 exchanges, 29 replies) is fluent because it masters a small closed world; this keeps that and widens it."""
import random
from chat_synth2 import NUM
import chat_synth10 as W

N = lambda k: NUM[k].replace("-", " ")


def pairs():
    P = []
    add = lambda q, a: P.append((q, a))
    for g in ["Hi!", "Hello!", "Hey!", "Hi there!", "Hello there!", "Good morning!", "Good afternoon!", "Good evening!", "Howdy!", "Hiya!"]:
        add(g, {"Good morning!": "good morning", "Good afternoon!": "good afternoon", "Good evening!": "good evening"}.get(g, "hello"))
    for b, r in [("Goodbye!", "goodbye"), ("Bye!", "bye"), ("See you later!", "see you soon"), ("Good night.", "sleep well"), ("Take care!", "you too"), ("See you tomorrow.", "see you tomorrow")]: add(b, r)
    for t in ["Thank you!", "Thanks!", "Thanks a lot.", "Thank you very much."]: add(t, "you are welcome")
    for s in ["Sorry!", "I am sorry.", "Excuse me."]: add(s, "that is okay")
    for q in ["How are you?", "How are you doing?", "How is it going?", "How is your day?", "How do you feel?", "Are you okay?", "What is up?"]: add(q, "i am fine")
    for q, a in [("What is your name?", "i am ctm"), ("Who are you?", "i am ctm"), ("What are you?", "a listening network"), ("Are you a person?", "no i am a network"),
                 ("Are you a robot?", "no i am a network"), ("Who made you?", "a curious human"), ("Can you hear me?", "yes i hear you"), ("Can you help me?", "i will try"),
                 ("Are you my friend?", "yes i am your friend"), ("Where are you?", "in the computer"), ("What can you do?", "i listen and answer"), ("Do you like me?", "yes i do"),
                 ("How old are you?", "i am new"), ("What time is it?", "i do not know"), ("What is the weather?", "i do not know")]: add(q, a)
    for f, a in W.FEEL.items(): add(f"I am {f}.", a.lower().rstrip("."))
    for n in W.NAMES[:20]: add(f"My name is {n}.", f"nice to meet you {n.lower()}")
    for x in W.LIKES[:15]: add(f"I like {x}.", "that sounds nice")
    for x in W.LIKES[:15]: add(f"Do you like {x}?", "yes i do")
    for a_, (snd, legs, col) in W.ANIMALS.items():
        if snd != "nothing": add(f"What does a {a_} say?" if a_[0] not in "aeiou" else f"What does an {a_} say?", snd)
    for th, c in W.COLORS.items(): add(f"What color is {th}?", c)
    for c, cp in W.CAPS.items(): add(f"What is the capital of {c}?", cp.lower())
    for o, p in list(W.OPP.items())[:20]: add(f"What is the opposite of {o}?", p)
    for i, d in enumerate(W.DAYS): add(f"What day comes after {d}?", W.DAYS[(i + 1) % 7].lower())
    for a_ in range(0, 11): add(f"What comes after {N(a_)}?", N(a_ + 1))
    for a_ in range(0, 11): add(f"Is {N(a_)} odd or even?", "even" if a_ % 2 == 0 else "odd")
    for a_ in range(0, 6):
        for b in range(0, 6): add(f"What is {N(a_)} plus {N(b)}?", N(a_ + b))
    r = random.Random(3)
    for _ in range(30):
        a_, b = r.sample(range(0, 11), 2); add(f"Which is bigger, {N(a_)} or {N(b)}?", N(max(a_, b)))
    for w in "cat dog sun red book tree fish bird moon star".split(): add(f"Spell {w}.", " ".join(w))
    for w in ["hello", "yes", "no", "cat", "dog", "music", "water", "apple", "thank you", "good"]: add(f"Say {w}.", w)
    seen, out = set(), []
    for q, a in P:
        if q not in seen: seen.add(q); out.append((q, a))
    return out


def synth_pairs(seed=0, max_reply=140): return pairs()


if __name__ == "__main__":
    p = pairs(); print(len(p), "exchanges,", len({a for _, a in p}), "distinct replies, mean reply", sum(len(a) for _, a in p) / len(p)); print(p[:5], p[-5:])
