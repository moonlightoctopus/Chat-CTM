"""Chat set v11 = what the usable chat model practises: v10 (wide small world, many wordings) + v8 direct skills (with held-out combinations) + v6 greetings.  No worked steps, no echo."""
import os, random
import chat_synth6, chat_synth7, chat_synth8, chat_synth10


def gen(seed=0, max_reply=140):
    out, seen = [], set()
    r = random.Random(seed)
    lead = chat_synth7.LEAD
    parts = [chat_synth10.gen(seed, max_reply), chat_synth8.gen(seed, max_reply), [x for x in chat_synth6.gen(seed, max_reply) if x[0] == "chat"]]
    for part in parts:
        for k, q, a in part:
            for variant in (q, r.choice(lead).format(q=q[0].lower() + q[1:]) if (r.random() < 0.35 and len(q) < 55 and k not in ("greet", "bye")) else None):
                if variant and variant not in seen: seen.add(variant); out.append((k, variant, a))
    r.shuffle(out)
    return out


def synth_pairs(seed=0, max_reply=140):
    if os.environ.get("SYNTH_SEEDS"):
        seen, res = set(), []
        for sd in [int(x) for x in os.environ["SYNTH_SEEDS"].split(",")]:
            for _, q, a in gen(sd, max_reply):
                if q not in seen: seen.add(q); res.append((q, a))
        return res
    return [(q, a) for _, q, a in gen(seed, max_reply)]
