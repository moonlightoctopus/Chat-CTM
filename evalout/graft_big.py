"""python evalout/graft_big.py ckpt.pt hear_arm.pt out.pt : put a Kaggle-trained hearing area (any size, from kaggle_hear.py) and its head into a model; the model's cfg gets the area size."""
import sys, torch
sys.path.insert(0, ".")
ck = torch.load(sys.argv[1], map_location="cpu"); hp = torch.load(sys.argv[2], map_location="cpu")
for k in [k for k in ck["model"] if k.startswith("hear_area.") or k.startswith("hear_head.")]: del ck["model"][k]
for k, v in hp["area"].items(): ck["model"]["hear_area." + k] = v
for k, v in hp["head"].items(): ck["model"]["hear_head." + k] = v
c = hp["cfg"]; ck["cfg"] = dict(ck["cfg"], pipe_area=1, pipe_area_h=c["h"], pipe_area_l=c["layers"], pipe_predict=int(c.get("predict", False)))
torch.save(ck, sys.argv[3]); print("grafted ->", sys.argv[3], "| area", c)
