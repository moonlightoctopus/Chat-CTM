"""Chat set v7 = v6 with MUCH more wording variety around each prompt (same replies).
Why: the exam failures are not hearing but memorising whole prompt strings; a prompt that is only slightly re-worded (another lead-in, tail or
filler) should give the identical reply, so the network has to read the operands and the task rather than recognise the whole sentence."""
import random
import chat_synth6
from chat_synth6 import lower1

LEAD = ["Please, {q}", "Tell me, {q}", "Quick question: {q}", "I want to know, {q}", "Can you tell me, {q}", "Hey, {q}", "Okay, {q}", "Um, {q}", "So, {q}",
        "Could you tell me, {q}", "Hello, {q}", "Hey there, {q}", "I was wondering, {q}", "Do you know, {q}", "Quickly, {q}", "Right, {q}", "Listen, {q}",
        "Excuse me, {q}", "One question, {q}", "Just wondering, {q}", "Help me out, {q}"]
TAIL = ["{q} Please.", "{q} Thanks.", "{q} For me.", "{q} Quickly.", "{q} Thank you.", "{q} I need to know."]


def gen(seed=0, max_reply=140):
    r = random.Random(seed * 7919 + 13)
    base = chat_synth6.gen(seed, max_reply)
    out, seen = list(base), {q for _, q, _ in base}
    for k, q, a in base:
        if k == "chat" or len(q) > 70: continue
        wrapped = any(q.startswith(w.split('{')[0]) for w in chat_synth6.WRAP + LEAD if w.split('{')[0])
        for _ in range(2):
            if r.random() < 0.5:
                if wrapped: continue
                f = r.choice(LEAD); q2 = f.format(q=lower1(q))
                if r.random() < 0.2: q2 = r.choice(TAIL).format(q=q2)
            else:
                q2 = r.choice(TAIL).format(q=q)
            if q2 not in seen: seen.add(q2); out.append((k, q2, a))
    r.shuffle(out)
    return out


def synth_pairs(seed=0, max_reply=140):
    return [(q, a) for _, q, a in gen(seed, max_reply)]
