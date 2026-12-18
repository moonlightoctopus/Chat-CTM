"""Chat set v9 = everything a usable chat model should keep: greetings / identity / small talk (v6 'chat' kinds), worked answers (v6) and the direct-answer skill exercises (v8, with its held-out combinations)."""
import chat_synth6, chat_synth8


def gen(seed=0, max_reply=140):
    out, seen = [], set()
    for k, q, a in chat_synth6.gen(seed, max_reply) + chat_synth8.gen(seed, max_reply):
        if q not in seen: seen.add(q); out.append((k if k != "chat" else "chat", q, a))
    import random; random.Random(seed).shuffle(out)
    return out


def synth_pairs(seed=0, max_reply=140): return [(q, a) for _, q, a in gen(seed, max_reply)]
