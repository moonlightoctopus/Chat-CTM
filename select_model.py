"""Compare checkpoints as chat partners: 60 prompts from the wide pool (seed 999, spoken in the Piper voice), first sentence of the reply vs the wanted reply.
python select_model.py ckpt1 ckpt2 ...      prints mean similarity, exact count, and 'greeting/chat' subset."""
import sys, os, random, difflib, re, torch, online, importlib
chat_synth11 = importlib.import_module(os.environ.get("SELECT_MOD", "chat_synth11"))
random.seed(5)
pool = chat_synth11.gen(999)
by = {}
for k, q, a in pool: by.setdefault(k, []).append((k, q, a))
items = []
for k, v in by.items(): items += random.sample(v, min(4, len(v)))
random.shuffle(items); items = items[:70]
for ck in sys.argv[1:]:
    m, st = online.load(ck, "data_toy.pt"); sims, ex, chat_sims = [], 0, []
    for k, q, a in items:
        mel = online.hear(q, st, "piper", "x", 0)
        r = online.reply(m, mel); first = lambda s: re.split(r"(?<=[.!?])\s", s.strip(), maxsplit=1)[0]
        s = difflib.SequenceMatcher(None, first(r).lower(), first(a).lower()).ratio(); sims.append(s); ex += first(r).lower() == first(a).lower()
        if k in ("greet", "bye", "status", "ident", "polite", "name", "feel"): chat_sims.append(s)
    print(f"{ck:22s} sim {sum(sims)/len(sims):.3f}  exact {ex}/{len(items)}  chat-kinds sim {sum(chat_sims)/max(len(chat_sims),1):.3f}", flush=True)
