"""python evalout/check_hear.py model.pt [dataset] : what does the model's HEARING head (its silent inner voice, CTC) write down for the questions - and does the transcript contain the number words, first and second?"""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import stream
torch.set_num_threads(6)
path = sys.argv[1]; name = sys.argv[2] if len(sys.argv) > 2 else "data_mathh.pt"
ck = torch.load(path, map_location="cpu"); cfg = dict(ck["cfg"], spont=0.0)
stream.STRIDE = 2; stream.S = 2; stream.LATENCY = 12
m = stream.build(cfg); m.load_state_dict(ck["model"]); m.eval()
items, st = stream.load_items(name, ["v0"], 2); sil = ((st["floor"] - st["mean"]) / st["std"])[None]
NW = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
first = second = n = 0; shown = 0; exact = 0
for mel, reply, say in items:
    words = [w for w in say.split() if w in NW]
    if len(words) < 2: continue
    T = mel.shape[0]; pad = (-T) % 32
    M = torch.cat([mel, sil.expand(pad + 40, -1)], 0)[None]; M = torch.cat([M, sil[None].expand(1, (-M.shape[1]) % 32, -1)], 1)
    FB = torch.full((1, M.shape[1]), stream.NONE, dtype=torch.long)
    with torch.no_grad(): outs = m(M, FB)
    ids = outs[1][0].argmax(-1).tolist(); txt = []; prev = -1
    for c in ids:
        if c != prev and c != 256 and 32 <= c < 127: txt.append(chr(c))
        prev = c
    txt = "".join(txt); n += 1
    first += words[0] in txt; second += words[1] in txt; exact += txt.strip() == say.strip()
    if shown < 8: print(f"  said: {say!r}\n  heard: {txt!r}"); shown += 1
print(f"{name}: {n} questions with two number words | transcript contains the FIRST-mentioned number word {first / n:.2f} | the SECOND {second / n:.2f} | whole sentence exactly right {exact / n:.2f}")
