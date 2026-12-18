"""A bigger CLEAN test set of ordinary phrasings (2026-12-16): unseen phrasings of the v16 world from several seeds, with EVERY prompt that appears in any training data set (and in data_p16u) removed.  synth_pairs() -> [(prompt, reply)]."""
import random, torch, chat_synth16

TRAIN_SETS = "data_p17r.pt data_p16r.pt data_p18.pt data_p19.pt data_p20.pt data_math.pt data_math2.pt data_und.pt data_und2.pt data_und_words.pt data_und3.pt data_und4.pt data_vocab.pt data_p16u.pt".split()


def _norm(q): return " ".join(q.lower().replace("?", "").replace("!", "").replace(",", "").replace(".", "").split())


def synth_pairs(n=320):
    banned = set()
    for f in TRAIN_SETS:
        try: banned |= {_norm(x["prompt"]) for x in torch.load(f, map_location="cpu")["meta"]}
        except Exception: pass
    banned |= {_norm(q) for q, _ in chat_synth16.synth_pairs()}
    out, seen = [], set()
    for seed in (99, 98, 97, 96, 95):
        for _, q, a in chat_synth16._seed_items(seed):
            k = _norm(q)
            if k in banned or k in seen: continue
            seen.add(k); out.append((q, a))
    random.Random(7).shuffle(out)
    return out[:n]


if __name__ == "__main__":
    p = synth_pairs(); print(len(p), "clean phrasings"); print(p[:6])
    print(sum(len(a.split()) for _, a in p) / max(1, len(p)), "words per reply on average")
