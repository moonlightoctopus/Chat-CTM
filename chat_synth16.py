"""Chat set v16: the v15 world with ONE CONSISTENT ANSWER PER INTENT.
Why (found 2026-12-01): in v15 the conversational replies were drawn at random per phrasing ('Who are you?' -> 'i am ctm a continuous model' in one wording, 'i am ctm' in another;
greetings, status, names all had 3-5 alternative replies, and chat_synth6 added more conflicting ones), so the network could not learn which reply goes with which question and
hedged to generic ones ('hello to you too' for 'What are you?').  Here the reply is a fixed function of the intent (chat_synth10d.det), the conflicting chat_synth6 items are gone,
conversational intents have extra wordings and are seen under more seeds (more lead-ins), and every item carries its KIND so the network can also be trained to tell kinds apart.
synth_pairs(): training world.  unseen_pairs(): phrasings from another seed that are NOT in the training world.   kind_of(): prompt -> kind."""
import os, random
import chat_synth7, chat_synth8, chat_synth10d, chat_synth12

CAP = 120
CONV = {"greet", "bye", "polite", "status", "ident", "feel", "name", "like", "talk", "unknown"}


def gen(seed=0, max_reply=140):
    out, seen = [], set(); r = random.Random(seed); lead = chat_synth7.LEAD
    for part in (chat_synth10d.gen(seed, max_reply), chat_synth8.gen(seed, max_reply)):
        for k, q, a in part:
            for variant in (q, r.choice(lead).format(q=q[0].lower() + q[1:]) if (r.random() < (0.55 if k in CONV else 0.35) and len(q) < 55 and k not in ("greet", "bye")) else None):
                if variant and variant not in seen: seen.add(variant); out.append((k, variant, chat_synth12.short(k, variant, a)))
    r.shuffle(out)
    return out


def _seed_items(seed):
    r = random.Random(seed); by = {}
    for k, q, a in gen(seed): by.setdefault(k, []).append((k, q, a))
    out = []
    for k, v in by.items(): r.shuffle(v); out += v[:CAP]
    return out


def _seeds_for(k):
    base = [int(x) for x in os.environ.get("SYNTH_SEEDS", "1,2,3").split(",")]
    return base + [4, 5, 6, 7, 8] if k in CONV else base


def _triples():
    seen, res = set(), []
    for sd in range(1, 9):
        for k, q, a in _seed_items(sd):
            if sd in _seeds_for(k) and q not in seen: seen.add(q); res.append((k, q, a))
    return res


def synth_pairs(seed=0, max_reply=140): return [(q, a) for _, q, a in _triples()]
def kind_of():
    d = {q: k for k, q, _ in _triples()}; d.update({q: k for k, q, _ in _seed_items(99)}); return d


def unseen_pairs(n=80, seed=99):
    train = {q for q, _ in synth_pairs()}
    items = [(q, a) for _, q, a in _seed_items(seed) if q not in train]
    random.Random(seed).shuffle(items)
    return items[:n]


if __name__ == "__main__":
    from collections import Counter
    t = _triples(); print(len(t), "training phrasings;", len({a for _, _, a in t}), "distinct replies;", Counter(k for k, _, _ in t).most_common())
    # consistency: does any reply-bearing question core have two replies?  check the user's own test questions
    d = {q.lower(): a for _, q, a in t}
    for q in ["what are you?", "who are you?", "how is your day going?", "what is your name?", "hi!", "hello!", "what is two plus three?"]:
        print(f"  {q!r}:", [(qq, a) for qq, a in d.items() if qq.endswith(q)][:4])
    print("unseen sample:", unseen_pairs()[:5])
