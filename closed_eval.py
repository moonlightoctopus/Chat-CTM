"""Score checkpoints on the 300-exchange closed world: free-running reply exact match from the spoken prompt (Piper), per speed.
python closed_eval.py ckpt1 ckpt2 ...   (dfast was never trained on: it shows robustness to a faster speaker)"""
import sys, torch, online
import os
d = torch.load(os.environ.get("DATA", "data_p13.pt")); ds = d["stats"]
for ck in sys.argv[1:]:
    m, st = online.load(ck, "data_toy.pt"); res = {}
    for mel, me in zip(d["mels"], d["meta"]):
        M = ((mel.float() - st["mean"]) / st["std"])[None]
        with torch.no_grad(): r = m.generate(M, max_len=len(me["reply"]) + 6)
        e = res.setdefault(me["tag"], [0, 0]); e[0] += r.strip() == me["reply"]; e[1] += 1
    print(f"{ck:22s} " + "  ".join(f"{t} {v[0]}/{v[1]}" for t, v in sorted(res.items())), flush=True)
