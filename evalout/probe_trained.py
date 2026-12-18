"""Were the practised words learned at all?  'say X' exactly as PRACTISED (same recordings) against new recordings of the same kind.  python evalout/probe_trained.py model.pt [...]"""
import sys, random
sys.path.insert(0, ".")
import torch, chat_fast as C
from stream import fitness_eval, load_items_norm
torch.set_num_threads(4)
for path in sys.argv[1:]:
    chat = C.Chat(path, None, False); m, sil = chat.m, chat.sil
    train = [it for it in load_items_norm("data_vocab.pt", ["v0"], chat.stride, chat.st) if it[2].startswith("say ")]
    train = random.Random(4).sample(train, 150); new = load_items_norm("data_vocab_test.pt", ["v0"], chat.stride, chat.st)[:150]
    res = []
    for items in (train, new): torch.manual_seed(1); res.append(fitness_eval(m, items, sil[None], "cpu", reps=1)[0])
    print(f"{path}: 'say X' as practised {res[0]:.3f} | new recordings of practised words {res[1]:.3f}", flush=True); chat.close()
