"""Chat set v15: MANY WORDINGS for the same short answers, so the model has to understand rather than memorise sentences.
Content = the v10/v8/v6 world with short plain replies (chat_synth12); every item appears in several phrasings (different templates and lead-ins
like 'Tell me,' / 'Hey,' / 'I want to know,').  Kinds are balanced (number comparisons no longer dominate).
synth_pairs(): union over SYNTH_SEEDS (default 1,2,3) - the training world.   unseen_pairs(): phrasings from a different seed that are NOT in the
training world - the test of replies to text it has not seen."""
import os, random
import chat_synth12

CAP = 120          # at most this many prompts per kind per seed


def _seed_items(seed):
    r = random.Random(seed); by = {}
    for k, q, a in chat_synth12.gen(seed):
        by.setdefault(k, []).append((k, q, a))
    out = []
    for k, v in by.items(): r.shuffle(v); out += v[:CAP]
    return out


def gen(seed=0, max_reply=140): return _seed_items(seed)


def synth_pairs(seed=0, max_reply=140):
    seeds = [int(x) for x in os.environ.get("SYNTH_SEEDS", "1,2,3").split(",")]
    seen, res = set(), []
    for sd in seeds:
        for _, q, a in _seed_items(sd):
            if q not in seen: seen.add(q); res.append((q, a))
    return res


def unseen_pairs(n=60, seed=99):
    train = {q for q, _ in synth_pairs()}
    items = [(q, a) for _, q, a in _seed_items(seed) if q not in train]
    random.Random(seed).shuffle(items)
    return items[:n]


if __name__ == "__main__":
    from collections import Counter
    p = synth_pairs(); print(len(p), "training prompts,", len({a for _, a in p}), "distinct answers")
    print(Counter(k for k, _, _ in _seed_items(1)).most_common())
    print("unseen examples:", unseen_pairs(8))
