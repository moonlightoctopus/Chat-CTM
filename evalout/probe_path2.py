"""Same questions, different RECORDINGS: the test file's own, the chat voice with the typed capitals, the chat voice in lower case.  python evalout/probe_path2.py model.pt"""
import sys
sys.path.insert(0, ".")
import torch, chat_fast as C
from stream import fitness_eval, load_items_norm

torch.manual_seed(0); chat = C.Chat(sys.argv[1], None, False); m, sil = chat.m, chat.sil
saved = load_items_norm("data_und_one.pt", ["v0"], chat.stride, chat.st)[:24]
def voiced(f): return [(chat.pool(chat.voice.mel(f(it[2]), chat.st)), it[1], it[2]) for it in saved]
def two(q, big):                                                     # put the full stop back between the fact and the question
    i = q.index(" what color"); fact, ask = q[:i], q[i + 1:]
    return f"{fact[0].upper() + fact[1:]}. {ask[0].upper() + ask[1:]}?" if big else f"{fact}. {ask}?"
plain = voiced(lambda q: q + "?"); low = voiced(lambda q: two(q, False)); cap = voiced(lambda q: two(q, True))
print(f"{sys.argv[1]} (of {len(saved)} familiar, training-test path); example text: {saved[0][2]!r}")
for items, label in ((saved, "the test file's own recordings"), (plain, "chat voice, NO full stop"), (low, "chat voice, full stop, lower case"), (cap, "chat voice, full stop, capitals (as you type)")):
    torch.manual_seed(1); ex, _ = fitness_eval(m, items, sil[None], "cpu", reps=1)
    print(f"   {label:42} right {round(ex * len(saved)):2d} | mean length {sum(len(i[0]) for i in items) / len(items):.0f} moments", flush=True)
chat.close()
