"""'say X.' for 48 of the words in data_vocab (each practised 16 times in 11c5c): what are the errors, and are they longer words?  python evalout/probe_vocab.py model.pt [...]"""
import sys, random
sys.path.insert(0, ".")
import torch, chat_fast as C, build_vocab as V
words, _ = V.vocabulary(); W = random.Random(5).sample(words, 48)
for path in sys.argv[1:]:
    torch.manual_seed(0); chat = C.Chat(path, None, False); res = []
    for i, w in enumerate(W):
        torch.manual_seed(50 + i); chat.r = C.Runner(chat.m, chat.sil, chat.r.S); out, _ = chat.ask(f"Say {w}."); res.append((w, out))
    ok = [w for w, o in res if w == o]; short = [(w, o) for w, o in res if len(w) <= 4]; long_ = [(w, o) for w, o in res if len(w) >= 6]
    print(f"{path}: right {len(ok)}/48 | 4 letters or fewer {sum(w == o for w, o in short)}/{len(short)} | 6 or more {sum(w == o for w, o in long_)}/{len(long_)}")
    print("   right:", " ".join(ok)); print("   wrong:", ", ".join(f"{w}->{o}" for w, o in res if w != o)[:900]); chat.close()
