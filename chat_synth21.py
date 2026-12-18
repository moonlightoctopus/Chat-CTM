"""MORE WORDINGS (p20): the same question world, generator seeds 57-88 (NEW phrasings on top of p16r, p17 (seeds 1-8), p18 (9-32) and p19 (33-56)).
The 80 unseen test phrasings and everything already used stay out.  kind_of() covers all of them so the question-kind aid keeps working."""
import chat_synth16 as c, chat_synth17 as c17, chat_synth19 as c19, chat_synth20 as c20

SEEDS = range(57, 89)


def _triples():
    seen = {q for q, _ in c.unseen_pairs(80)} | {q for _, q, _ in c17._triples()} | {q for _, q, _ in c19._triples()} | {q for _, q, _ in c20._triples()}; res = []
    for sd in SEEDS:
        for k, q, a in c._seed_items(sd):
            if q not in seen: seen.add(q); res.append((k, q, a))
    return res


def synth_pairs(seed=0, max_reply=140): return [(q, a) for _, q, a in _triples()]
def kind_of():
    d = dict(c20.kind_of()); d.update({q: k for k, q, _ in _triples()}); return d


if __name__ == "__main__":
    t = _triples(); print(len(t), "new phrasings;", len({a for _, _, a in t}), "distinct replies")
    from collections import Counter
    print(Counter(k for k, _, _ in t).most_common(30))
