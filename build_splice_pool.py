"""Pool of (kind, question, reply) for SPLICED training: chat_synth16's world under 40 wording seeds (many more frames x fillers than the 8 seeds that were recorded), minus the unseen test phrasings.  -> splice_pool.json"""
import json, re, chat_synth16 as c16
un = {q for q, _ in c16.unseen_pairs(80)}; seen, pool = set(un), []
for sd in range(1, 41):
    for k, q, a in c16._seed_items(sd):
        if q not in seen: seen.add(q); pool.append((k, q, a))
    print(sd, len(pool), flush=True)
json.dump(pool, open("splice_pool.json", "w")); print("pool", len(pool), "phrasings,", len({a for _, _, a in pool}), "distinct replies")
