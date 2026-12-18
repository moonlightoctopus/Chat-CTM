"""Chat set v17 = chat_synth16 (one consistent reply per intent) with MORE WORDINGS: every kind is seen under seeds 1-8 (v16: only the conversational kinds were), and the 80 unseen test phrasings
(chat_synth16.unseen_pairs) are removed so the test stays honest.  Why: longer training on v16 only memorised the training phrasings (trained exact .08 -> .30, unseen exact stayed .04)."""
import chat_synth16 as c


def _triples():
    unseen = {q for q, _ in c.unseen_pairs(80)}; seen, res = set(unseen), []
    for sd in range(1, 9):
        for k, q, a in c._seed_items(sd):
            if q not in seen: seen.add(q); res.append((k, q, a))
    return res


def synth_pairs(seed=0, max_reply=140): return [(q, a) for _, q, a in _triples()]
def kind_of():
    d = dict(c.kind_of()); d.update({q: k for k, q, _ in _triples()}); return d


if __name__ == "__main__":
    from collections import Counter
    t = _triples(); print(len(t), "training phrasings;", len({a for _, _, a in t}), "distinct replies;", Counter(k for k, _, _ in t).most_common(8))
