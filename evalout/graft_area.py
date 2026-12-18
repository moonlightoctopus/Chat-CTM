"""python evalout/graft_area.py ckpt.pt hear_pre.pt out.pt : the same model with the pre-trained hearing area put in (what stream.py --area does on the laptop)."""
import sys, torch
sys.path.insert(0, ".")
ck = torch.load(sys.argv[1], map_location="cpu"); hp = torch.load(sys.argv[2], map_location="cpu")
for k, v in hp.items():
    if k.startswith("lin."): ck["model"]["hear_head." + k[4:]] = v
    else: ck["model"]["hear_area." + k] = v
ck["cfg"] = dict(ck["cfg"], pipe_area=1)
torch.save(ck, sys.argv[3]); print("grafted ->", sys.argv[3])
