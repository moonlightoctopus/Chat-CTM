"""MORE WORDINGS (p18): the same question world as chat_synth17, generator seeds 9-32 (13.7k NEW phrasings on top of the 8.2k of seeds 1-8).
The 80 unseen test phrasings stay out.  kind_of() covers all of them so the question-kind aid keeps working."""
import chat_synth16 as c, chat_synth17 as c17

SEEDS = range(9, 33)


def _triples():
    seen = {q for q, _ in c.unseen_pairs(80)} | {q for _, q, _ in c17._triples()}; res = []
    for sd in SEEDS:
        for k, q, a in c._seed_items(sd):
            if q not in seen: seen.add(q); res.append((k, q, a))
    return res


def synth_pairs(seed=0, max_reply=140): return [(q, a) for _, q, a in _triples()]
def kind_of():
    d = dict(c17.kind_of()); d.update({q: k for k, q, _ in _triples()}); return d


if __name__ == "__main__":
    t = _triples(); print(len(t), "new phrasings;", len({a for _, _, a in t}), "distinct replies")
