"""python evalout/check_leak.py : do the UNSEEN test prompts (data_p16u / mathu / mathh) occur in any training set (p16r, p17r, p18, math)?  Prompts compared after the same cleaning stream.py uses."""
import re, sys, torch
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()
R = r"C:\Users\neilb\OneDrive\ChatCTM_relay\data"
def prompts(name):
    d = torch.load(R + "\\" + name, map_location="cpu")
    return [clean(me["prompt"]) for me in d["meta"]], d["meta"]
train = {}
for n in ("data_p16r.pt", "data_p17r.pt", "data_p18.pt", "data_math.pt"):
    p, _ = prompts(n); train[n] = set(p); print(f"{n:16s} {len(p):6d} utterances, {len(train[n]):5d} distinct prompts", flush=True)
for t in ("data_p16u.pt", "data_mathu.pt", "data_mathh.pt"):
    p, meta = prompts(t); S = set(p); print(f"\nTEST {t}: {len(p)} utterances, {len(S)} distinct prompts")
    for n, T in train.items():
        both = S & T; print(f"   in {n:14s}: {len(both):4d} of {len(S)} distinct test prompts" + ("   <-- LEAK" if both else ""))
        if both and len(both) <= 6: print("        e.g.", sorted(both)[:6])
